import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import c2x_analysis as A
man = A.manifest(); M = A.meta(man)
pid = {}
for e in man:
    c = e["component"]
    if c == "RP": continue
    if c in ("MA", "R", "Q"):
        h = A.meta.__code__ and None
for i, h in enumerate(M.hid):
    parts = h.split("|")
    M.loc[i, "key"] = (parts[0] + "|" + M.at[i, "cell"] + "|" + parts[2]) if parts[0] in ("MA", "R", "Q") else h
def joint_weights(H, rng, B=A.B):
    W = np.zeros((B + 1, len(H))); W[0] = 1.0
    strata = H.component + "|" + H.cell
    strata = strata.where(H.component != "E", H.stratum)
    for _, idx in H.groupby(strata).indices.items():
        keys = H.key.values[idx]; uk = np.unique(keys)
        members = {k: idx[keys == k] for k in uk}
        draws = rng.integers(0, len(uk), size=(B, len(uk)))
        for b in range(B):
            for d in draws[b]:
                W[b + 1, members[uk[d]]] += 1.0
    return W
print("units shared across records:", (M[M.component != "E"].groupby("key").record.nunique() == 2).mean())
W0 = A.weights(M, np.random.default_rng(20261212)); W1 = joint_weights(M, np.random.default_rng(20261212))
stats = ["F1 P(D) MA pooled", "F2 AX-AY pooled", "F3 T-W pooled", "F4 PE MA strong tertile pooled", "F4 contrast low-evidence minus strong pooled", "F7 first-both share N pooled", "F1 trend gradient (t3-t1) pooled"]
rows = []
for cfg in A.CONFIGS:
    H = A.history_table(A.request_rows(cfg, man), M)
    S0, S1 = A.stats(H, W0), A.stats(H, W1)
    for s in stats:
        p, l0, h0 = A.summarize(S0[s]); _, l1, h1 = A.summarize(S1[s])
        rows.append(dict(config=cfg, stat=s, est=round(p, 3), sep=f"({l0:.2f}, {h0:.2f})", joint=f"({l1:.2f}, {h1:.2f})", width_ratio=round((h1 - l1) / (h0 - l0), 2) if h0 > l0 else np.nan, excl0_sep=(l0 > 0) or (h0 < 0), excl0_joint=(l1 > 0) or (h1 < 0)))
R = pd.DataFrame(rows); R.to_csv(sys.argv[2], index=False)
print(R.to_string())
print("median width ratio", R.width_ratio.median()); print("zero-exclusion changes:\n", R[R.excl0_sep != R.excl0_joint].to_string())
