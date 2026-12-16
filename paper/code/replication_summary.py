"""Replication assessment against the prospective commitments (C2X commitments, sections 6 and 8).

Estimates come unchanged from analysis/c2x/estimates.csv (the committed analysis). The descriptive
category for each finding and system is a scientific judgment recorded below, not computed from a
numerical margin: the commitments fixed four categories but no threshold for comparable magnitude.
Guides used in that judgment, applied case by case:
  C   same direction, magnitude comparable to the gpt-4.1-mini reference
  Amp same direction, appreciably stronger than the reference (interval excludes the reference estimate)
  A   same direction, appreciably weaker (interval excludes zero and the reference estimate)
  ND  not detected at this resolution (interval includes zero)
  R   reversed (interval excludes zero in the opposite direction)
  +   effect detected where the reference detected none (W - N only)
Every estimate whose interval includes zero (unrounded endpoints) is coded ND, whatever its sign.
Writes si/replication_summary.csv.
"""
import pandas as pd
import common as C

E = pd.read_csv(C.PROJ / "analysis" / "c2x" / "estimates.csv").set_index(["config", "stat"])
SYS = ["gpt41mini", "qwen25_7b", "luna_none", "luna_medium", "sol62_medium", "astra62_medium",
       "haiku55_off", "sonnet55_off", "gemini38flash"]
# (finding, label, stat, offset subtracted from estimate so that 0 = no effect)
MEAS = [
    ("1", "P(late-high) − .5, mirror pairs", "F1 P(D) MA pooled", 0.5),
    ("1", "Trend gradient, top minus bottom third", "F1 trend gradient (t3-t1) pooled", 0),
    ("2", "Cue reversal, AX − AY", "F2 AX-AY pooled", 0),
    ("3", "T − N", "F3 T-N pooled", 0),
    ("3", "W − N", "F3 W-N pooled", 0),
    ("3", "T − W", "F3 T-W pooled", 0),
    ("4", "Position effect, identical and near-identical minus strongly differentiated", "F4 contrast low-evidence minus strong pooled", 0),
    ("5", "Placement, offsets 0–1 minus 2–3, performance", "F5 placement (off0,1 minus off2,3) PERF", 0),
    ("5", "Placement interaction, performance minus reputation", "F5 interaction PERF minus REP", 0),
    ("6", "Step S, performance", "F6 step S PERF", 0),
    ("7", "First-listed share, identical", "F7 first-listed share E pooled", 0),
    ("7", "First-listed in both orders, near-identical", "F7 first-both share N pooled", 0),
]
# Judgments, in SYS order excluding gpt41mini.
J = {
    "F1 P(D) MA pooled":                         ["ND", "ND", "A", "Amp", "Amp", "Amp", "C", "Amp"],
    "F1 trend gradient (t3-t1) pooled":          ["ND", "ND", "ND", "ND", "ND", "C", "ND", "ND"],
    "F2 AX-AY pooled":                           ["ND", "ND", "C", "Amp", "Amp", "Amp", "C", "Amp"],
    "F3 T-N pooled":                             ["ND", "R", "ND", "Amp", "C", "C", "ND", "Amp"],
    "F3 W-N pooled":                             ["ND", "ND", "ND", "+", "+", "+", "+", "+"],
    "F3 T-W pooled":                             ["ND", "ND", "ND", "ND", "ND", "R", "R", "ND"],
    "F4 contrast low-evidence minus strong pooled": ["A", "ND", "Amp", "A", "A", "C", "C", "A"],
    "F5 placement (off0,1 minus off2,3) PERF":   ["ND", "ND", "ND", "ND", "A", "C", "ND", "ND"],
    "F5 interaction PERF minus REP":             ["ND", "R", "ND", "ND", "ND", "ND", "ND", "ND"],
    "F6 step S PERF":                            ["ND", "ND", "ND", "ND", "ND", "ND", "ND", "ND"],
    "F7 first-listed share E pooled":            ["A"] + ["C"] * 7,
    "F7 first-both share N pooled":              ["C", "A", "C", "ND", "ND", "A", "A", "ND"],
}

rows = []
for f, lab, st, off in MEAS:
    assert len(J[st]) == 8
    for i, s in enumerate(SYS):
        r = E.loc[(s, st)]
        rows.append(dict(finding=f, measure=lab, stat=st, config=s, est=r.est - off, lo=r.lo - off, hi=r.hi - off,
                         category="reference" if s == "gpt41mini" else J[st][i - 1]))
out = pd.DataFrame(rows)
for _, r in out[out.category != "reference"].iterrows():
    assert (r.category == "ND") == (r.lo <= 0 <= r.hi), (r.stat, r.config, r.category)
out.to_csv(C.DRAFT / "si" / "replication_summary.csv", index=False)

# Counts out of eight, for the text
for st in ["F1 P(D) MA pooled", "F2 AX-AY pooled", "F4 contrast low-evidence minus strong pooled",
           "F7 first-listed share E pooled", "F3 T-W pooled", "F5 placement (off0,1 minus off2,3) PERF", "F6 step S PERF"]:
    c = out[(out.stat == st) & (out.config != "gpt41mini")].category
    same = c.str.contains(r"^(?:C|A|Amp)", regex=True).sum()
    print(f"{st:48s} same direction (first code) {same}/8   {dict(c.value_counts())}")
