"""Post hoc: pairwise agreement among systems in near-identical comparisons, by display order.

Choices are re-derived from the logged chosen label (requests.csv 'value') and the manifest's
label-to-role map. Y is the record with the higher block-10 value (asserted from the rendered table).
Uncertainty: cluster bootstrap over the 12 numerical pairs, each of which appears under both record
types and both orders, so all four requests of a numerical pair move together. Systems are fixed.
"""
import json, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
PROJ = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "si" / "agreement_near_identical.csv"
man = {}
for l in open(PROJ / "design" / "c2x_manifest.jsonl"):
    e = json.loads(l)
    if e["component"] == "Q" and e["pair_id"].startswith("N"):
        rows = {}
        for ln in e["request"]["messages"][1]["content"].splitlines():
            p = [x.strip() for x in ln.split("|")]
            if len(p) == 12 and p[0] != "Agent":
                rows[e["roles"][p[0]]] = [int(x) for x in p[1:]]
        assert rows["Y"][9] > rows["X"][9]
        man[e["id"]] = dict(record=e["record"], pair=e["pair_id"], yfirst=e["display_order"][0] == "Y", roles=e["roles"])
r = pd.read_csv(PROJ / "analysis" / "c2x" / "requests.csv")
r = r[r.id.isin(man) & (r.status == "ok")].copy()
r["chose_Y"] = [man[i]["roles"].get(v) == "Y" for i, v in zip(r.id, r.value)]
r["record"] = [man[i]["record"] for i in r.id]; r["pair"] = [man[i]["pair"] for i in r.id]; r["yfirst"] = [man[i]["yfirst"] for i in r.id]
REPL = ["qwen25_7b", "luna_none", "luna_medium", "sol62_medium", "astra62_medium", "haiku55_off", "sonnet55_off", "gemini38flash"]
SIX = ["luna_medium", "sol62_medium", "astra62_medium", "haiku55_off", "sonnet55_off", "gemini38flash"]
SETS = {"eight replication": REPL, "nine with gpt-4.1-mini": ["gpt41mini"] + REPL, "six (near-zero strong PE)": SIX}
W = r.pivot_table(index=["pair", "record", "yfirst"], columns="config", values="chose_Y", aggfunc="first")

def stats(W, systems):
    out = {}
    for yf in (True, False):
        sub = W.xs(yf, level="yfirst")[systems]
        ag = []
        for _, row in sub.iterrows():
            pr = [row[a] == row[b] for a, b in itertools.combinations(systems, 2) if pd.notna(row[a]) and pd.notna(row[b])]
            ag.append(np.mean(pr))
        out[yf] = (np.mean(ag), sum(len(set(row.dropna())) == 1 for _, row in sub.iterrows()), len(sub),
                   float(sub.mean().mean()))
    return out

rng = np.random.default_rng(20261213)
pairs = sorted(W.index.get_level_values("pair").unique())
rows = []
for name, systems in SETS.items():
    s = stats(W, systems)
    boot = []
    for _ in range(2000):
        pick = rng.choice(pairs, len(pairs), replace=True)
        Wb = pd.concat([W.xs(p, level="pair", drop_level=False) for p in pick])
        Wb.index = pd.MultiIndex.from_tuples([(f"{k}_{i}", rec, yf) for i, (k, rec, yf) in enumerate(Wb.index)], names=W.index.names)
        b = stats(Wb, systems); boot.append((b[True][0], b[False][0], b[True][0] - b[False][0]))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    rows.append(dict(set=name, n_systems=len(systems), agree_Yfirst=s[True][0], agree_Ysecond=s[False][0], diff=s[True][0] - s[False][0],
                     diff_lo=lo[2], diff_hi=hi[2], Yfirst_lo=lo[0], Yfirst_hi=hi[0], Ysecond_lo=lo[1], Ysecond_hi=hi[1],
                     unanimous_Yfirst=s[True][1], unanimous_Ysecond=s[False][1], histories=s[True][2],
                     shareY_Yfirst=s[True][3], shareY_Ysecond=s[False][3]))
res = pd.DataFrame(rows); res.to_csv(OUT, index=False)
pd.set_option("display.width", 250); print(res.round(3).to_string())
print("missing cells:", int(W[["gpt41mini"] + REPL].isna().sum().sum()))
