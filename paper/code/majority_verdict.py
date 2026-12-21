"""Post hoc: the eight-system panel's majority verdict in each comparison, by listing order.

For each comparison (one numerical pair under one record type) and each listing order, count how
many of the eight replication systems chose each candidate. The verdict is the candidate chosen by
five or more systems, or a tie at four and four. Across the two listing orders, a comparison's
verdict is classed as kept (same candidate both times), reversed (different candidates), tie in one
order, or tie in both. Reversals are further split by whether the panel chose the first-listed
candidate in both orders or the second-listed candidate in both orders.

Comparison sets: near-identical (cue cell N, 24 comparisons) and strongly differentiated (mirror
pairs in the top slope-difference tertile, 32 comparisons), using the same definitions as
code/c2x_analysis.py, which is imported for the manifest and the tertile assignment.
Composition checks: two seven-system panels, each dropping one gpt-6-luna configuration, and a
nine-system panel adding gpt-4.1-mini (odd panels cannot tie).
Uncertainty: cluster bootstrap over numerical pairs (pair_id), so both record types and both orders
of a numerical pair move together. Systems are fixed.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "code"))
import c2x_analysis as ca  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "si" / "majority_verdict.csv"
OUT_DETAIL = Path(__file__).resolve().parents[1] / "si" / "majority_verdict_by_comparison.csv"
REPL = ["qwen25_7b", "luna_none", "luna_medium", "sol62_medium", "astra62_medium",
        "haiku55_off", "sonnet55_off", "gemini38flash"]
NINE = ["gpt41mini"] + REPL
SEVEN_NO_NONE = [c for c in REPL if c != "luna_none"]
SEVEN_NO_MED = [c for c in REPL if c != "luna_medium"]

H = ca.meta(ca.manifest())
strong = set(H[(H.component == "MA") & (H.tert == 3)].hid)
near = set(H[(H.component == "Q") & (H.cell == "N")].hid)
assert len(near) == 24 and len(strong) == 32, (len(near), len(strong))

r = pd.read_csv(PROJ / "analysis" / "c2x" / "requests.csv")
r = r[r.hid.isin(near | strong) & (r.status == "ok")].copy()
# s == 1: the reference role (X for cue pairs, D for mirror pairs) listed first. y == 1: chose that role.
r["chose_first"] = np.where(r.s == 1, r.y == 1, r.y == 0)
r["pair"] = r.hid.str.split("|").str[2]


def verdicts(systems):
    rows = []
    for hid, g in r[r.config.isin(systems)].groupby("hid"):
        rec = {}
        for s, gs in g.groupby("s"):
            assert len(gs) == len(systems), (hid, s, len(gs))
            n_ref = int(gs.y.sum())  # systems choosing the reference role
            n_first = int(gs.chose_first.sum())
            half = len(systems) / 2
            ref_v = "tie" if n_ref == half else ("ref" if n_ref > half else "other")
            first_v = "tie" if n_first == half else ("first" if n_first > half else "second")
            rec[s] = (ref_v, first_v, n_ref, n_first)
        a, b = rec[1], rec[-1]
        if a[0] == "tie" and b[0] == "tie":
            cls = "tie both"
        elif "tie" in (a[0], b[0]):
            cls = "tie one"
        elif a[0] == b[0]:
            cls = "kept"
        else:
            cls = "reversed first" if a[1] == "first" else "reversed second"
        rows.append(dict(hid=hid, set="near-identical" if hid in near else "strongly differentiated",
                         pair=hid.split("|")[2], record=hid.split("|")[1],
                         n_ref_refFirst=a[2], n_ref_refSecond=b[2], n_first_refFirst=a[3], n_first_refSecond=b[3],
                         verdict_refFirst=a[0], verdict_refSecond=b[0], cls=cls))
    return pd.DataFrame(rows)


CLASSES = ["kept", "reversed first", "reversed second", "tie one", "tie both"]
rng = np.random.default_rng(20261219)
summary, details = [], []
for name, systems in (("eight replication", REPL),
                      ("seven without gpt-6-luna at effort none", SEVEN_NO_NONE),
                      ("seven without gpt-6-luna at medium effort", SEVEN_NO_MED),
                      ("nine with gpt-4.1-mini", NINE)):
    D = verdicts(systems)
    D["panel"] = name
    details.append(D)
    for st, g in D.groupby("set"):
        pairs = sorted(g.pair.unique())
        counts = g.cls.value_counts().reindex(CLASSES, fill_value=0)
        rev = (g.cls.str.startswith("reversed")).mean()
        boot = []
        byp = {p: gp for p, gp in g.groupby("pair")}
        for _ in range(4000):
            pick = rng.choice(pairs, len(pairs), replace=True)
            gb = pd.concat([byp[p] for p in pick])
            boot.append(gb.cls.str.startswith("reversed").mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        summary.append(dict(panel=name, set=st, comparisons=len(g), numerical_pairs=len(pairs),
                            **{c: int(counts[c]) for c in CLASSES},
                            share_reversed=rev, share_reversed_lo=lo, share_reversed_hi=hi))

S = pd.DataFrame(summary)
S.to_csv(OUT, index=False)
pd.concat(details).to_csv(OUT_DETAIL, index=False)
pd.set_option("display.width", 250)
print(S.round(3).to_string())
Dn = details[0][details[0].set == "near-identical"]
print("\nnear-identical, eight systems, verdict with reference role first vs second:")
print(pd.crosstab(Dn.verdict_refFirst, Dn.verdict_refSecond))
print("\nby numerical pair (both record types same class?):")
print(Dn.groupby("pair").cls.agg(lambda x: "/".join(x)).to_string())
