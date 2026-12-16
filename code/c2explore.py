"""C2 exploratory analyses (2026-12-11). POST HOC: designed after the C2 data were seen, in response to
Eric's exploration brief of 2026-12-11. No API calls. Writes CSVs to analysis/c2_explore/.

    python3 c2explore.py

1. Paired-order patterns per core and cell (DD, UU, first, second), by whole-record trend quartile,
   and late versus early placement on the same 72 cores.
2. Record summaries as predictors of choice in arm A (logit with cell x wording fixed effects and
   cell-specific position terms): recency-weighted level differences, recent windows, final-movement
   magnitude, peak position, and the whole-record least-squares slope. Then lambda fitted on arms A
   and C jointly, and a late-only fit used to predict early placement.
3. Forecasts matched to choices for the same core, record, and disclosure.
4. Disclosure effects by wording, triple shares, and keyword rates in the reasoning text.
Numerical "Down" and "Up" are the manifest roles: Down's last two moves fall into the shared final value.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from c2explore_data import load, OUT

warnings.filterwarnings("ignore")
T = np.arange(11)


def diff_series(core, place):
    d = np.array(core, float)
    up = np.r_[np.zeros(4), d] if place == "late" else np.r_[0, d, np.zeros(3)]
    return -2 * up                                     # Down minus Up, block by block


def rw(diff, lam):
    w = lam ** np.arange(10, -1, -1)
    return float((w * diff).sum() / w.sum())


def features(pairs):
    rows = []
    for k, p in pairs.items():
        for place in ("late", "early"):
            x = diff_series(p["core"], place)
            d = np.array(p["core"], float)
            r = dict(pair_id=k, place=place, slope=np.polyfit(T, x, 1)[0], win2=x[-2:].mean(), win3=x[-3:].mean(),
                     win5=x[-5:].mean(), mag_last2=-d[4], peak_gap=int(np.argmax(-np.r_[np.zeros(4), d])) - int(np.argmax(np.r_[np.zeros(4), d])))
            for lam in np.round(np.arange(.5, 1.0, .02), 2):
                r[f"rw{int(round(lam * 100))}"] = rw(x, lam)
            rows.append(r)
    return pd.DataFrame(rows)


def pattern(x):
    s = x.D.sum()
    if s == 2:
        return "DD"
    if s == 0:
        return "UU"
    return "first" if (x.role == x.first_role).all() else "second"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, E, pairs = load()
    df = df.rename(columns={"C": "level"})
    F = features(pairs)
    X = df[df.arm.isin(["A", "C"])].copy()
    X["D"] = (X.role == "D").astype(int)
    X["firstD"] = (X.first_role == "D").astype(int)
    X["place"] = np.where(X.arm == "A", "late", "early")
    X = X.merge(F, on=["pair_id", "place"])
    X["cw"] = X.cell + "_" + X.wording

    # 1. patterns
    P = X.groupby(["arm", "cell", "pair_id"]).apply(pattern).rename("pat").reset_index()
    P = P.merge(F[F.place == "late"][["pair_id", "slope"]], on="pair_id")
    P.to_csv(OUT / "patterns.csv", index=False)
    A = P[P.arm == "A"].copy()
    A["slope_q"] = pd.qcut(A.slope, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    A.groupby([A.cell.str[:4], "slope_q"]).pat.value_counts(normalize=True).unstack().to_csv(OUT / "patterns_by_trend.csv")
    sub = set(P[P.arm == "C"].pair_id)
    Z = P[P.pair_id.isin(sub) & P.cell.str.endswith("S0")]
    Z.groupby(["cell", "arm"]).pat.value_counts(normalize=True).unstack().to_csv(OUT / "patterns_late_early.csv")
    W = Z.pivot_table(index=["cell", "pair_id"], columns="arm", values="pat", aggfunc="first")
    pd.crosstab(W.A, W.C).to_csv(OUT / "patterns_transition_late_to_early.csv")

    # 2. summaries
    XA = X[X.arm == "A"]
    base = smf.logit("D ~ C(cw) + firstD:C(cell)", XA).fit(disp=0)
    out = []
    for c in [c for c in F.columns if c not in ("pair_id", "place")]:
        if XA[c].std() < 1e-9:
            continue
        m = smf.logit(f"D ~ C(cw) + firstD:C(cell) + {c}", XA).fit(disp=0, method="bfgs", maxiter=3000)
        out.append(dict(summary=c, ll_gain=m.llf - base.llf, coef=m.params[c]))
    pd.DataFrame(out).sort_values("ll_gain", ascending=False).to_csv(OUT / "summaries_armA.csv", index=False)
    S0 = X[(X.disclosure == "S0") & X.pair_id.isin(sub)]
    fits = []
    for c in [c for c in F.columns if c.startswith("rw")] + ["slope"]:
        m = smf.logit(f"D ~ C(cell)*firstD + {c}", S0).fit(disp=0, method="bfgs", maxiter=3000)
        fits.append(dict(summary=c, ll=m.llf))
    fits = pd.DataFrame(fits).sort_values("ll", ascending=False)
    fits.to_csv(OUT / "lambda_fit_A_and_C.csv", index=False)
    L, Ce = S0[S0.place == "late"], S0[S0.place == "early"]
    pred = []
    for c in [fits.summary.iloc[0], "slope"]:
        m = smf.logit(f"D ~ C(cell)*firstD + {c}", L).fit(disp=0, method="bfgs", maxiter=3000)
        for nm, d in (("late", L), ("early", Ce)):
            g = d.assign(pred=m.predict(d)).groupby("cell")[["D", "pred"]].mean().reset_index()
            pred.append(g.assign(summary=c, placement=nm))
    pd.concat(pred).to_csv(OUT / "late_fit_predicts_early.csv", index=False)

    # 3. forecasts and choices
    G = df[df.arm == "G"].copy()
    G["gap"] = G.fc_U - G.fc_D
    Pc = X[X.arm == "A"].groupby(["record", "decision", "disclosure", "pair_id"]).apply(pattern).rename("pat").reset_index()
    M = Pc.merge(G[["record", "disclosure", "pair_id", "gap", "fc_U", "fc_D", "level"]], on=["record", "disclosure", "pair_id"])
    M["forecast"] = np.select([M.gap < 0, M.gap == 0, M.gap > 0], ["Down higher", "equal", "Up higher"])
    M.to_csv(OUT / "forecast_choice_matched.csv", index=False)
    pd.crosstab([M.record, M.decision, M.disclosure, M.forecast], M.pat).to_csv(OUT / "forecast_choice_crosstab.csv")

    # 4. disclosure, wording, triples, text
    AA = df[df.arm == "A"].copy()
    AA["D"] = (AA.role == "D").astype(int)
    AA.groupby(["record", "decision", "wording", "disclosure"]).D.mean().unstack().assign(
        diff=lambda t: t.S1 - t.S0).to_csv(OUT / "disclosure_by_wording.csv")
    B = df[df.arm == "B"]
    B.groupby(["record", "decision", "disclosure"]).role.value_counts(normalize=True).unstack().to_csv(OUT / "tripleB_shares.csv")
    kw = {"fixed_process": r"fixed probab|independent|unchanged|same probab|stationar",
          "average": r"average|mean\b|overall",
          "equal_average": r"(same|equal|identical) (overall |average|mean)|averages? (are|is) (the same|equal|identical)|both (have|average)",
          "recent": r"recent|last (two|three|few)|latest",
          "trend": r"trend|upward|downward|improv|increas|declin|decreas",
          "stable": r"stabl|consisten|steady",
          "variability": r"variab|fluctuat|volatil|inconsisten"}
    for k, v in kw.items():
        AA[k] = AA.text.str.lower().str.contains(v, regex=True)
    AA.groupby(["record", "decision", "disclosure"])[list(kw)].mean().to_csv(OUT / "text_rates_by_cell.csv")
    AA.groupby(["record", "decision", "disclosure", "equal_average"]).D.agg(["mean", "size"]).to_csv(OUT / "equal_average_and_choice.csv")
    print("written to", OUT)


if __name__ == "__main__":
    main()
