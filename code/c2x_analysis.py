"""C2X analysis (2026-12-12), implementing the prospective commitments in
'C2X Cross-Model Replication — Design and Prospective Analysis Commitments (2026-12-12).md', sections 6-7 and 9.

    python3 c2x_analysis.py [--fits]      writes analysis/c2x/

Unit = history. Intervals = cluster bootstrap over histories within component x record x cell
(2,000 resamples). The same resampled histories are used for every configuration, so differences
between configurations (same stimuli) are paired. RP (repeat block) is excluded from all estimates
except the stability comparison. gpt-4.1-mini reference values come from the existing C2/C2F logs
for the same source requests.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "c2x"
MAN = ROOT / "design" / "c2x_manifest.jsonl"
CONFIGS = ["gpt41mini", "qwen25_7b", "luna_none", "luna_medium", "sol62_medium", "astra62_medium",
           "haiku55_off", "sonnet55_off", "gemini38flash"]
R1 = {"MA": "D", "R": "D", "Q": "X", "E": "X1"}
B = 2000
T = np.arange(11)


def final(paths):
    best = {}
    for p in paths:
        if not Path(p).exists():
            continue
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") != "response":
                continue
            if r["id"] not in best or r["retry"] >= best[r["id"]]["retry"]:
                best[r["id"]] = r
    return best


def log_for(cfg):
    if cfg == "gpt41mini":
        return None
    for base in (ROOT / "data" / "c2x_main", Path.home() / ".local" / "m2m-status-momentum" / "c2x_main"):
        p = base / cfg / "responses.jsonl"
        if p.exists():
            return p
    return None


def table(e):
    rows = {}
    for line in e["request"]["messages"][-1]["content"].splitlines():
        p = [s.strip() for s in line.split("|")]
        if len(p) == 12 and p[0] in e["candidates"]:
            rows[p[0]] = np.array([float(x) for x in p[1:]])
    return rows


def manifest():
    return [json.loads(l) for l in open(MAN)]


def request_rows(cfg, man):
    """One row per request with status and choice (None if not ok)."""
    if cfg == "gpt41mini":
        fin = final(sorted((ROOT / "data" / "c2").glob("responses*.jsonl")) + [ROOT / "data" / "c2f" / "responses.jsonl"])
        key = lambda e: e["source_id"]
    else:
        fin = final([log_for(cfg)]) if log_for(cfg) else {}
        key = lambda e: e["id"]
    out = []
    for e in man:
        if cfg == "gpt41mini" and e["component"] == "RP":
            continue
        r = fin.get(key(e))
        inv = {v: k for k, v in e["roles"].items()}
        r1 = R1[e["component"] if e["component"] != "RP" else e["repeat_of"].split("|")[0]]
        comp = e["component"]
        tb = table(e)
        x1 = tb[inv[r1]]
        x2 = tb[[k for k in e["candidates"] if k != inv[r1]][0]]
        ident = x1 == x2
        trail = 0
        for t in range(10, -1, -1):
            if not ident[t]:
                break
            trail += 1
        if comp == "MA":
            hid = f"MA|{e['record']}|{e['pair_id']}"
            cell = "MA"
        elif comp == "R":
            hid = f"R|{e['record']}|{e['pair_id']}"
            cell = f"off{int(e['offset'])}"
        elif comp == "Q":
            hid = f"Q|{e['record']}|{e['pair_id']}"
            cell = e["cue_cell"]
        elif comp == "E":
            hid = e["id"]
            cell = "E"
        else:
            hid, cell = None, "RP"
        ok = bool(r) and r["status"] == "ok"
        out.append(dict(config=cfg, id=e["id"], component=comp, record=e["record"], cell=cell, hid=hid,
                        source_id=e["source_id"], repeat_of=e.get("repeat_of"),
                        s=1 if e["display_order"][0] == r1 else -1, first_label=e["candidates"][0],
                        status=r["status"] if r else "missing", value=r["value"] if ok else None,
                        y=(int(r["value"] == inv[r1]) if ok else np.nan),
                        first=(int(r["value"] == e["candidates"][0]) if ok else np.nan),
                        dslope=float(np.polyfit(T, x1, 1)[0] - np.polyfit(T, x2, 1)[0]), trail=trail,
                        x1=x1, x2=x2,
                        out_tokens=(r.get("usage") or {}).get("out") if r else None,
                        reasoning_tokens=(r.get("usage") or {}).get("reasoning") if r else None,
                        cost=r.get("cost") if r else None, finish=r.get("finish_reason") if r else None))
    return pd.DataFrame(out)


def history_table(df, hids_meta):
    """Per-history fields aligned to the global history list. NaN where data are missing."""
    d = df[df.component != "RP"]
    H = hids_meta.copy()
    by = {h: g for h, g in d.groupby("hid")}
    for col in ("pr1", "delta", "tb", "fb", "ob", "sb", "firstE"):
        H[col] = np.nan
    for i, h in enumerate(H.hid):
        g = by.get(h)
        if g is None or g.y.isna().any():
            continue
        if H.at[i, "component"] == "E":
            f = g["first"].iloc[0]
            H.at[i, "firstE"] = f
            H.at[i, "pr1"] = g.y.iloc[0]
            continue
        yf, ys = g[g.s == 1].y.iloc[0], g[g.s == -1].y.iloc[0]
        H.at[i, "pr1"] = (yf + ys) / 2
        H.at[i, "delta"] = yf - ys
        H.at[i, "tb"], H.at[i, "fb"] = float(yf and ys), float(yf and not ys)
        H.at[i, "ob"], H.at[i, "sb"] = float(not yf and not ys), float(not yf and ys)
    return H


def meta(man):
    rows = {}
    for e in man:
        c = e["component"]
        if c == "RP":
            continue
        if c == "MA":
            h, cell = f"MA|{e['record']}|{e['pair_id']}", "MA"
        elif c == "R":
            h, cell = f"R|{e['record']}|{e['pair_id']}", f"off{int(e['offset'])}"
        elif c == "Q":
            h, cell = f"Q|{e['record']}|{e['pair_id']}", e["cue_cell"]
        else:
            h, cell = e["id"], "E"
        if h not in rows:
            inv = {v: k for k, v in e["roles"].items()}
            tb = table(e)
            if c == "E":
                ds = 0.0
            else:
                r1 = R1[c]
                other = [k for k in e["candidates"] if k != inv[r1]][0]
                ds = float(np.polyfit(T, tb[inv[r1]], 1)[0] - np.polyfit(T, tb[other], 1)[0])
            rows[h] = dict(hid=h, component=c, record=e["record"], cell=cell, dslope=ds)
    H = pd.DataFrame(list(rows.values()))
    H["tert"] = 0
    for rec in ("PERF", "REP"):
        m = (H.component == "MA") & (H.record == rec)
        H.loc[m, "tert"] = pd.qcut(H.loc[m, "dslope"].abs().rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    H["stratum"] = H.component + "|" + H.record + "|" + H.cell
    return H


def weights(H, rng):
    W = np.zeros((B + 1, len(H)))
    W[0] = 1.0
    for _, idx in H.groupby("stratum").indices.items():
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            np.add.at(W[b + 1], idx[draws[b]], 1.0)
    return W


def wmean(W, x, mask):
    valid = mask & ~np.isnan(x)
    num, den = W @ np.where(valid, x, 0.0), W @ valid.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def stats(H, W):
    """Returns dict name -> vector over (point, bootstrap reps)."""
    S = {}
    c, r, cell, tert = H.component.values, H.record.values, H.cell.values, H.tert.values
    pr1, dl, fE = H.pr1.values.astype(float), H.delta.values.astype(float), H.firstE.values.astype(float)
    pat = {k: H[k].values.astype(float) for k in ("tb", "fb", "ob", "sb")}
    for rec in ("PERF", "REP"):
        R_ = r == rec
        S[f"F1 P(D) MA {rec}"] = wmean(W, pr1, (c == "MA") & R_)
        for t in (1, 2, 3):
            S[f"F1 P(D) MA tertile{t} {rec}"] = wmean(W, pr1, (c == "MA") & R_ & (tert == t))
        S[f"F1 trend gradient (t3-t1) {rec}"] = S[f"F1 P(D) MA tertile3 {rec}"] - S[f"F1 P(D) MA tertile1 {rec}"]
        for k in pat:
            S[f"MA pattern {k} {rec}"] = wmean(W, pat[k], (c == "MA") & R_)
        for q in ("AY", "AX", "T", "W", "N"):
            S[f"P(X) {q} {rec}"] = wmean(W, pr1, (cell == q) & R_)
        S[f"F2 AX-AY {rec}"] = S[f"P(X) AX {rec}"] - S[f"P(X) AY {rec}"]
        S[f"F3 T-N {rec}"] = S[f"P(X) T {rec}"] - S[f"P(X) N {rec}"]
        S[f"F3 W-N {rec}"] = S[f"P(X) W {rec}"] - S[f"P(X) N {rec}"]
        S[f"F3 T-W {rec}"] = S[f"P(X) T {rec}"] - S[f"P(X) W {rec}"]
        S[f"F4 PE identical (E) {rec}"] = 2 * wmean(W, fE, (c == "E") & R_) - 1
        S[f"F4 PE N {rec}"] = wmean(W, dl, (cell == "N") & R_)
        S[f"F4 PE AX {rec}"] = wmean(W, dl, (cell == "AX") & R_)
        S[f"F4 PE MA all {rec}"] = wmean(W, dl, (c == "MA") & R_)
        S[f"F4 PE MA strong tertile {rec}"] = wmean(W, dl, (c == "MA") & R_ & (tert == 3))
        S[f"F4 PE low-evidence (E,N) {rec}"] = (S[f"F4 PE identical (E) {rec}"] + S[f"F4 PE N {rec}"]) / 2
        S[f"F4 contrast low-evidence minus strong {rec}"] = S[f"F4 PE low-evidence (E,N) {rec}"] - S[f"F4 PE MA strong tertile {rec}"]
        for k in range(4):
            S[f"P(D) offset{k} {rec}"] = wmean(W, pr1, (cell == f"off{k}") & R_)
            S[f"PE offset{k} {rec}"] = wmean(W, dl, (cell == f"off{k}") & R_)
            S[f"first-both offset{k} {rec}"] = wmean(W, pat["fb"], (cell == f"off{k}") & R_)
        P = [S[f"P(D) offset{k} {rec}"] for k in range(4)]
        S[f"F5 placement (off0,1 minus off2,3) {rec}"] = (P[0] + P[1]) / 2 - (P[2] + P[3]) / 2
        S[f"F6 step S {rec}"] = (P[1] - P[2]) - ((P[0] - P[1]) + (P[2] - P[3])) / 2
        S[f"F7 first-listed share E {rec}"] = wmean(W, fE, (c == "E") & R_)
        S[f"F7 first-both share N {rec}"] = wmean(W, pat["fb"], (cell == "N") & R_)
    for base in ("F1 P(D) MA", "F1 trend gradient (t3-t1)", "F2 AX-AY", "F3 T-N", "F3 W-N", "F3 T-W",
                 "F4 PE low-evidence (E,N)", "F4 PE MA strong tertile", "F4 contrast low-evidence minus strong",
                 "F5 placement (off0,1 minus off2,3)", "F6 step S", "F7 first-listed share E", "F7 first-both share N"):
        S[f"{base} pooled"] = (S[f"{base} PERF"] + S[f"{base} REP"]) / 2
    S["F5 interaction PERF minus REP"] = S["F5 placement (off0,1 minus off2,3) PERF"] - S["F5 placement (off0,1 minus off2,3) REP"]
    return S


def summarize(vec):
    pt, bs = vec[0], vec[1:]
    bs = bs[~np.isnan(bs)]
    if np.isnan(pt) or len(bs) < 100:
        return pt, np.nan, np.nan
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------- joint model fits (prospective boundary evaluation, F7 prediction) ----------

def fits(df, cfg):
    import c2_joint_models as J
    out, preds = [], []
    d0 = df[(df.component != "RP") & df.y.notna()].copy()
    d0["gate_open"] = (d0.trail < 3).astype(float)
    d0["ds"] = d0.component
    d0["sub"] = d0.cell
    for rec in ("PERF", "REP"):
        d = d0[(d0.record == rec) & d0.component.isin(["MA", "R"])].reset_index(drop=True)
        d["y"] = d.y.astype(int)
        for name, k in (("slope", 3), ("rw", 4), ("gate", 4)):
            r = J.fit(name, d)
            out.append(dict(config=cfg, record=rec, model=name, nll=r.fun, aic=2 * r.fun + 2 * k, n=len(d),
                            converged=bool(r.success), **J.params(name, r.x)))
        # F7: slope + position fitted without E and N; predict E first-listed share and N first-both share
        dtr = d0[(d0.record == rec) & ~d0.cell.isin(["E", "N"])].reset_index(drop=True)
        dtr["y"] = dtr.y.astype(int)
        r = J.fit("slope", dtr)
        beta, gam, sig = r.x[0], r.x[1], float(np.exp(r.x[2]))
        from scipy.stats import norm
        u = sig * J.GH_X
        pE = float(J.GH_W @ norm.cdf(gam + u))                     # identical: dslope 0, first-listed share
        dN = d0[(d0.record == rec) & (d0.cell == "N")]
        fbN = []
        for h, g in dN.groupby("hid"):
            v = beta * g.dslope.iloc[0] + u
            fbN.append(J.GH_W @ (norm.cdf(v + gam) * (1 - norm.cdf(v - gam))))
        preds.append(dict(config=cfg, record=rec, beta=beta, gamma=gam, sigma=sig,
                          pred_first_E=pE, pred_first_both_N=float(np.mean(fbN)) if fbN else np.nan))
    F = pd.DataFrame(out)
    F["daic"] = F.aic - F.groupby("record").aic.transform("min")
    return F, pd.DataFrame(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", action="store_true")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    a = ap.parse_args()
    cfgs = a.configs.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    man = manifest()
    M = meta(man)
    W = weights(M, np.random.default_rng(20261212))
    req = {c: request_rows(c, man) for c in cfgs}
    allreq = pd.concat(req.values())
    allreq.drop(columns=["x1", "x2"]).to_csv(OUT / "requests.csv", index=False)

    # completeness and format failures
    comp = allreq.groupby(["config", "component"]).status.apply(lambda s: dict(Counter(s))).unstack()
    comp.to_csv(OUT / "status_by_component.csv")
    print(comp.to_string())

    Hs = {c: history_table(req[c], M) for c in cfgs}
    St = {c: stats(Hs[c], W) for c in cfgs}
    rows = []
    for c in cfgs:
        for k, v in St[c].items():
            pt, lo, hi = summarize(v)
            rows.append(dict(config=c, stat=k, est=pt, lo=lo, hi=hi))
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "estimates.csv", index=False)
    # paired differences: each configuration minus gpt-4.1-mini, and the pre-specified within-family contrasts
    pairs = [(c, "gpt41mini") for c in cfgs if c != "gpt41mini"] + [
        ("luna_medium", "luna_none"), ("sol62_medium", "luna_medium"), ("astra62_medium", "sol62_medium"),
        ("astra62_medium", "luna_medium"), ("sonnet55_off", "haiku55_off")]
    drows = []
    for x, y in pairs:
        if x not in St or y not in St:
            continue
        for k in St[x]:
            pt, lo, hi = summarize(St[x][k] - St[y][k])
            drows.append(dict(contrast=f"{x} - {y}", stat=k, est=pt, lo=lo, hi=hi))
    pd.DataFrame(drows).to_csv(OUT / "contrasts.csv", index=False)

    # request-level agreement with gpt-4.1-mini on the same prompts
    g = req.get("gpt41mini")
    agr = []
    if g is not None:
        gm = g.set_index("id").value
        for c in cfgs:
            if c == "gpt41mini":
                continue
            d = req[c][req[c].component != "RP"].set_index("id")
            both = d.value.notna() & gm.reindex(d.index).notna()
            for comp_, dd in d[both].groupby("component"):
                agr.append(dict(config=c, component=comp_, n=len(dd), same=float((dd.value == gm.reindex(dd.index)).mean())))
    pd.DataFrame(agr).to_csv(OUT / "agreement_with_gpt41mini.csv", index=False)

    # repeat block stability versus order dependence
    stab = []
    for c in cfgs:
        if c == "gpt41mini":
            continue
        d = req[c].set_index("id")
        rp = d[d.component == "RP"]
        same = [(r.value == d.at[r.repeat_of, "value"]) for _, r in rp.iterrows()
                if r.value is not None and d.at[r.repeat_of, "value"] is not None]
        H = Hs[c]
        paired = H[H.component.isin(["MA", "Q", "R"]) & H.delta.notna()]
        stab.append(dict(config=c, repeat_n=len(same), repeat_same=float(np.mean(same)) if same else np.nan,
                         order_invariant_share=float((paired.delta == 0).mean())))
    pd.DataFrame(stab).to_csv(OUT / "stability.csv", index=False)

    # token use
    tok = allreq[allreq.config != "gpt41mini"].groupby("config").agg(
        n=("id", "size"), out_mean=("out_tokens", "mean"), out_median=("out_tokens", "median"),
        reasoning_mean=("reasoning_tokens", "mean"), cost=("cost", "sum"))
    tok.to_csv(OUT / "tokens_and_cost.csv")

    if a.fits:
        Fs, Ps = [], []
        for c in cfgs:
            F, P = fits(req[c], c)
            Fs.append(F)
            Ps.append(P)
            print(F.round(3).to_string(index=False))
        pd.concat(Fs).to_csv(OUT / "joint_fits.csv", index=False)
        pd.concat(Ps).to_csv(OUT / "f7_predictions.csv", index=False)
    print("written", OUT)


if __name__ == "__main__":
    main()
