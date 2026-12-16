"""Joint model comparison on existing C2 and C2F data (2026-12-12). Post hoc, descriptive.

Question (GPT directive 2026-12-12, Q1 and Q3): can a continuous historical-evidence-plus-position
model account for the paired response patterns and the placement gradient, or does a threshold
or gated alternative do better?

Data: ASSIGN-S0 requests only (the condition C2F shares with C2), both record types, fitted
separately by record type.
  C2 arm A (mirror pairs, late placement), C2 arm C (early placement), C2 arm E identical pairs,
  C2F block Q (cue cells), C2F block R (placement gradient).
Histories are parsed from the rendered prompt tables, choices from the logged CHOICE value.
No API requests.

Model: for history pair h and request i,
  P(choose r1 | u_h) = Phi(v_h + u_h + gamma * s_i),  u_h ~ N(0, sigma^2),
  s_i = +1 if r1 is listed first, -1 otherwise.
r1 is the record with later high values (C2: D; C2F cue cells: X; gradient: D; identical: X1).
Evidence v_h:
  slope : beta * dslope
  rw    : beta * drw(lambda), recency-weighted level, weights lambda**(11 - t)
  gate  : beta * dslope * (1 if fewer than 3 trailing blocks are identical else alpha)
  dead  : beta * sign(dslope) * max(|dslope| - tau, 0)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "c2_joint"
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()


def final(paths):
    best = {}
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            if r.get("kind") != "response":
                continue
            k = r["id"]
            if k not in best or r["retry"] > best[k]["retry"]:
                best[k] = r
    return best


def table(e):
    txt = e["request"]["messages"][-1]["content"]
    rows = {}
    for line in txt.splitlines():
        parts = [s.strip() for s in line.split("|")]
        if len(parts) == 12 and parts[0] in e["candidates"]:
            rows[parts[0]] = np.array([float(x) for x in parts[1:]])
    return rows


def build():
    out = []
    srcs = [("c2", ROOT / "design" / "c2_manifest.jsonl", sorted((ROOT / "data" / "c2").glob("responses*.jsonl"))),
            ("c2f", ROOT / "design" / "c2f_manifest.jsonl", [ROOT / "data" / "c2f" / "responses.jsonl"])]
    for study, man, logs in srcs:
        fin = final(logs)
        for l in open(man):
            e = json.loads(l)
            if e.get("response_type") != "choice" or len(e["candidates"]) != 2:
                continue
            if e["decision"] != "ASSIGN" or e["disclosure"] != "S0":
                continue
            if study == "c2" and e["block"] not in ("A", "C", "E"):
                continue
            r = fin.get(e["id"])
            if not r or r["status"] != "ok":
                continue
            inv = {v: k for k, v in e["roles"].items()}
            r1 = {"A": "D", "C": "D", "E": "X1", "Q": "X", "R": "D"}[e["block"]]
            r2 = [k for k in inv if k != r1][0]
            T = table(e)
            x1, x2 = T[inv[r1]], T[inv[r2]]
            ident = (x1 == x2)
            trail = 0
            for t in range(10, -1, -1):
                if ident[t]:
                    trail += 1
                else:
                    break
            if study == "c2":
                ds = {"A": "C2 arm A", "C": "C2 arm C", "E": "C2 identical"}[e["block"]]
                sub = ds
            elif e["block"] == "Q":
                ds, sub = "C2F cues", "C2F " + e["cue_cell"]
            else:
                ds, sub = "C2F gradient", f"C2F offset {int(e['offset'])}"
            hist = f"{study}|{e['block']}|{e['record']}|{e['pair_id']}"
            out.append(dict(study=study, ds=ds, sub=sub, record=e["record"], hid=hist,
                            s=1 if e["display_order"][0] == r1 else -1,
                            y=int(r["value"] == inv[r1]), x1=x1, x2=x2, trail=trail))
    return pd.DataFrame(out)


T = np.arange(11)


def slope(x):
    return np.polyfit(T, x, 1)[0]


def features(df):
    df = df.copy()
    df["dslope"] = [slope(a) - slope(b) for a, b in zip(df.x1, df.x2)]
    df["gate_open"] = (df.trail < 3).astype(float)
    return df


_DX = {}


def drw(df, lam):
    key = id(df)
    if key not in _DX:
        _DX[key] = np.stack([a - b for a, b in zip(df.x1, df.x2)])
    w = lam ** (10 - T)
    return _DX[key] @ (w / w.sum())


MODELS = {
    "slope": dict(k=3),
    "rw": dict(k=4),
    "gate": dict(k=4),
    "dead": dict(k=4),
}


def evidence(name, th, df, cache):
    beta = th[0]
    if name == "slope":
        return beta * df.dslope.values
    if name == "rw":
        lam = 1 / (1 + np.exp(-th[3]))
        return beta * drw(df, lam)
    if name == "gate":
        a = 1 / (1 + np.exp(-th[3]))
        return beta * df.dslope.values * np.where(df.gate_open.values == 1, 1.0, a)
    if name == "dead":
        tau = np.exp(th[3])
        d = df.dslope.values
        return beta * np.sign(d) * np.maximum(np.abs(d) - tau, 0)


def nll(th, name, df, groups):
    v = evidence(name, th, df, None)
    gam, sig = th[1], np.exp(th[2])
    eta = v[:, None] + gam * df.s.values[:, None] + sig * GH_X[None, :]
    p = norm.cdf(eta)
    y = df.y.values[:, None]
    lp = np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-300, None))
    S = np.zeros((groups.max() + 1, len(GH_X)))
    np.add.at(S, groups, lp)
    return -np.log(np.exp(S) @ GH_W).sum()


def fit(name, df):
    groups = pd.factorize(df["hid"])[0]
    best = None
    starts = {"slope": [[1, 1.5, 0]], "rw": [[0.3, 1.5, 0, x] for x in (-1, 0.5, 1.5, 3)],
              "gate": [[1, 1.5, 0, x] for x in (-2, 0, 2)], "dead": [[1, 1.5, 0, x] for x in (-3, -1, 0)]}[name]
    for s0 in starts:
        r = minimize(nll, np.array(s0, float), args=(name, df, groups), method="Nelder-Mead",
                     options=dict(maxiter=6000, xatol=1e-6, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    return best


def predict(name, th, df):
    """Expected P(r1) and paired-pattern probabilities per history pair."""
    v = evidence(name, th, df, None)
    gam, sig = th[1], np.exp(th[2])
    d = df.assign(v=v)
    rows = []
    for h, g in d.groupby("hid", sort=False):
        u = sig * GH_X
        base = g.v.iloc[0] + u
        p_first = norm.cdf(base + gam)   # r1 listed first
        p_second = norm.cdf(base - gam)  # r1 listed second
        pr = dict(hid=h, ds=g.ds.iloc[0], sub=g["sub"].iloc[0], n=len(g),
                  pred_p=float(np.mean([GH_W @ (p_first if s == 1 else p_second) for s in g.s])),
                  obs_p=g.y.mean())
        if len(g) == 2 and set(g.s) == {1, -1}:
            pr.update(pred_tb=GH_W @ (p_first * p_second), pred_fb=GH_W @ (p_first * (1 - p_second)),
                      pred_ob=GH_W @ ((1 - p_first) * (1 - p_second)), pred_sb=GH_W @ ((1 - p_first) * p_second))
            yf = g[g.s == 1].y.iloc[0]
            ys = g[g.s == -1].y.iloc[0]
            pr.update(obs_tb=float(yf and ys), obs_fb=float(yf and not ys), obs_ob=float(not yf and not ys),
                      obs_sb=float(not yf and ys))
        rows.append(pr)
    return pd.DataFrame(rows)


def params(name, th):
    out = dict(beta=th[0], gamma=th[1], sigma=float(np.exp(th[2])))
    if name == "rw":
        out["lambda"] = float(1 / (1 + np.exp(-th[3])))
    if name == "gate":
        out["alpha"] = float(1 / (1 + np.exp(-th[3])))
    if name == "dead":
        out["tau"] = float(np.exp(th[3]))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = features(build())
    print(df.groupby(["record", "ds"]).agg(n=("y", "size"), p=("y", "mean"), gate_open=("gate_open", "mean")).round(3))
    fits, preds = [], []
    for rec in ("PERF", "REP"):
        d = df[df.record == rec].reset_index(drop=True)
        for name in MODELS:
            r = fit(name, d)
            k = MODELS[name]["k"]
            fits.append(dict(record=rec, model=name, nll=r.fun, k=k, aic=2 * r.fun + 2 * k, n=len(d),
                             converged=r.success, **params(name, r.x)))
            p = predict(name, r.x, d)
            p["record"], p["model"] = rec, name
            preds.append(p)
    F = pd.DataFrame(fits)
    F["daic"] = F.aic - F.groupby("record").aic.transform("min")
    F.to_csv(OUT / "fits.csv", index=False)
    print(F.round(3).to_string(index=False))
    P = pd.concat(preds)
    P.to_csv(OUT / "predictions_by_history.csv", index=False)
    agg = P.groupby(["record", "model", "sub"]).agg(
        n_hist=("hid", "size"), obs_p=("obs_p", "mean"), pred_p=("pred_p", "mean"),
        obs_tb=("obs_tb", "mean"), pred_tb=("pred_tb", "mean"), obs_fb=("obs_fb", "mean"), pred_fb=("pred_fb", "mean"),
        obs_ob=("obs_ob", "mean"), pred_ob=("pred_ob", "mean"), obs_sb=("obs_sb", "mean"), pred_sb=("pred_sb", "mean"))
    agg.to_csv(OUT / "fit_by_subset.csv")
    order = ["C2 arm A", "C2 arm C", "C2 identical", "C2F offset 0", "C2F offset 1", "C2F offset 2", "C2F offset 3",
             "C2F AY", "C2F AX", "C2F N", "C2F T", "C2F W", "C2F PX", "C2F PY"]
    for rec in ("PERF", "REP"):
        for m in MODELS:
            a = agg.loc[(rec, m)].reindex(order)
            print(f"\n{rec} {m}")
            print(a[["n_hist", "obs_p", "pred_p", "obs_tb", "pred_tb", "obs_fb", "pred_fb", "obs_ob", "pred_ob"]].round(2).to_string())
    # Q3: content-decided share by |dslope| bin, gate-open late-placement pairs (C2 arm A + C2F offsets 0-1 + cue cells)
    D = df.copy()
    D["absd"] = D.dslope.abs()
    rows = []
    for rec in ("PERF", "REP"):
        best = P[(P.record == rec) & (P.model == "slope")]
        h = D[(D.record == rec) & (D.gate_open == 1) & (D.ds != "C2 identical")].groupby("hid")[["absd", "dslope"]].first()
        b = best.set_index("hid").join(h, how="inner").dropna(subset=["obs_tb"])
        neg = b.dslope < 0  # orient so "content" means the slope-favored record in both orders
        for o, f in (("obs", ""), ("pred", "")):
            tb, ob = b[f"{o}_tb"].copy(), b[f"{o}_ob"].copy()
            b.loc[neg, f"{o}_tb"], b.loc[neg, f"{o}_ob"] = ob[neg], tb[neg]
        b["bin"] = pd.cut(b.absd, [0, .25, .5, .75, 1, 1.5, 2, 3, 9])
        g = b.groupby("bin", observed=True).agg(n=("obs_tb", "size"), obs_content=("obs_tb", "mean"), pred_content=("pred_tb", "mean"),
                                                obs_first=("obs_fb", "mean"), pred_first=("pred_fb", "mean"),
                                                obs_reverse=("obs_ob", "mean"), pred_reverse=("pred_ob", "mean"))
        g["record"] = rec
        rows.append(g.reset_index())
    Q3 = pd.concat(rows)
    Q3.to_csv(OUT / "q3_content_share_by_trend.csv", index=False)
    print("\nQ3 (gate-open pairs, slope model predictions; content = later-high record in both orders)")
    print(Q3.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
