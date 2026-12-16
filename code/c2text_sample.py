"""POST HOC (2026-12-11). Draws the 48-response reasoning-text sample: 2 responses per record x decision x disclosure x wording
stratum of arm A, seed 20261212. Writes analysis/c2_explore/text_sample_48.csv and prints each response with its table.
The hand codes are in analysis/c2_explore/text_sample_48_coded.csv (single coder, Claude)."""
import numpy as np, pandas as pd
from c2explore_data import load, OUT
df, E, pairs = load()
A = df[df.arm == "A"]
rng = np.random.default_rng(20261212)
S = pd.concat([g.iloc[rng.choice(len(g), 2, replace=False)] for _, g in A.groupby(["record", "decision", "disclosure", "wording"])]).reset_index(drop=True)
S["n"] = range(1, len(S) + 1)
S[["n", "id", "record", "decision", "disclosure", "wording", "role", "label"]].to_csv(OUT / "text_sample_48.csv", index=False)
for _, r in S.iterrows():
    print(f"#### {r.n} {r.id} {r.wording} chose {r.label} ({r.role})")
    print("\n".join(ln for ln in E[r.id]["request"]["messages"][1]["content"].splitlines() if "|" in ln))
    print(r.text.strip(), "\n")
