"""Post hoc sensitivity analysis: placement and step contrasts with each core's four placements resampled together.

The committed analysis resampled each placement offset separately (code/c2x_analysis.py). Here the unit of
resampling is the core: a core enters a resample with all four offsets. Cores with a missing history at any
offset are dropped for that system and record type. Writes si/placement_core_bootstrap.csv.
"""
import sys
import numpy as np
import pandas as pd
import common as C

sys.path.insert(0, str(C.PROJ / "code"))
import c2x_analysis as A  # noqa: E402

B = 20000
man = A.manifest()
M = A.meta(man)
rows = []
for cfg in C.CONFIGS:
    H = A.history_table(A.request_rows(cfg, man), M)
    for rec in ("PERF", "REP"):
        R = H[(H.component == "R") & (H.record == rec)].copy()
        R["core"] = R.hid.str.split("|").str[2].str[:4]
        R["k"] = R.cell.str[-1].astype(int)
        P = R.pivot_table(index="core", columns="k", values="pr1").dropna()
        X = P[[0, 1, 2, 3]].values
        step = lambda p: (p[..., 1] - p[..., 2]) - ((p[..., 0] - p[..., 1]) + (p[..., 2] - p[..., 3])) / 2
        place = lambda p: (p[..., 0] + p[..., 1]) / 2 - (p[..., 2] + p[..., 3]) / 2
        rng = np.random.default_rng(20261216)
        means = X[rng.integers(0, len(X), size=(B, len(X)))].mean(axis=1)
        m = X.mean(axis=0)
        for name, f in (("step S", step), ("placement", place)):
            lo, hi = np.percentile(f(means), [2.5, 97.5])
            rows.append(dict(config=cfg, record=rec, stat=name, cores=len(X), est=float(f(m)), lo=lo, hi=hi))
out = pd.DataFrame(rows)
out.to_csv(C.DRAFT / "si" / "placement_core_bootstrap.csv", index=False)
print(out.round(3).to_string())
