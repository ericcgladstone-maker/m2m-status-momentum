"""Verify every value logged in figures/plotted_values.csv against the analysis outputs.

This script does not import common.py or make_figures.py. It reads the analysis CSVs and the
replication manifest directly, derives each expected value by its own lookup rules, and compares.
Exit status 1 if any value is unmatched or differs by more than 1e-9.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

DRAFT = Path(__file__).resolve().parents[1]
PROJ = DRAFT.parent
A = PROJ / "analysis" / "c2x"


def load(name, key):
    out = {}
    with open(A / name) as f:
        for r in csv.DictReader(f):
            out[tuple(r[k] for k in key)] = r
    return out


EST = load("estimates.csv", ["config", "stat"])
REC = load("reconcile_estimates.csv", ["config", "stat"])
RCON = load("reconcile_contrasts.csv", ["contrast", "stat"])
DEC = load("bound_decomposition.csv", ["config", "group"])
BM = {k: v for k, v in load("bound_model_benchmark.csv", ["config", "record", "model"]).items() if k[2] == "slope"}
MAN = [json.loads(l) for l in open(PROJ / "design" / "c2x_manifest.jsonl")]
COL = {"": "est", "lo": "lo", "hi": "hi"}


def table(e):
    rows = {}
    for line in e["request"]["messages"][1]["content"].splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) == 12 and p[0] != "Agent":
            rows[p[0]] = [float(x) for x in p[1:]]
    return rows


def roles(e):
    t = table(e)
    return {e["roles"][lab]: t[lab] for lab in t}


def slope(v):
    return np.polyfit(np.arange(1, 12), v, 1)[0]


def manifest_value(item):
    m = re.match(r"slope difference (h\d+)", item)
    if m:
        for e in MAN:
            if e["component"] == "MA" and e["pair_id"] == m.group(1) and e["record"] == "PERF":
                r = roles(e)
                return slope(r["D"]) - slope(r["U"])
    m = re.match(r"(AX|AY) slope X-Y (\w+)", item)
    if m:
        for e in MAN:
            if e["component"] == "Q" and e["pair_id"] == m.group(2) and e["record"] == "PERF":
                r = roles(e)
                return slope(r["X"]) - slope(r["Y"])
    m = re.match(r"N (pair|slope) (X|Y)( block(\d+))?", item)
    if m:
        for e in MAN:
            if e["component"] == "Q" and e["pair_id"] == "N00" and e["record"] == "PERF":
                v = roles(e)[m.group(2)]
                return v[int(m.group(4)) - 1] if m.group(1) == "pair" else slope(v)
    return None


def expected(fig, panel, item):
    if fig == "1":
        return manifest_value(item)
    if fig == "2" and panel == "A":
        m = re.match(r"P\(D\) (PERF|REP|pooled)( lo| hi)? (\w+)$", item)
        b = (m.group(2) or "").strip()
        return float(EST[(m.group(3), f"F1 P(D) MA {m.group(1)}")][COL[b]])
    if fig == "2" and panel == "B":
        m = re.match(r"P\(X\) (AX|AY) pooled (\w+)$", item)
        if m:
            c = m.group(2)
            return (float(EST[(c, f"P(X) {m.group(1)} PERF")]["est"]) + float(EST[(c, f"P(X) {m.group(1)} REP")]["est"])) / 2
        m = re.match(r"AX-AY pooled (\w+)$", item)
        return float(EST[(m.group(1), "F2 AX-AY pooled")]["est"])
    if fig == "3" and panel == "A":
        m = re.match(r"(Identical|Near-identical|Strongly differentiated)( lo| hi)? (\w+)$", item)
        stat = {"Identical": "PE identical (E) | pooled", "Near-identical": "PE near-identical (N) | pooled",
                "Strongly differentiated": "PE strong trend (MA top tertile) | pooled"}[m.group(1)]
        return float(REC[(m.group(3), stat)][COL[(m.group(2) or "").strip()]])
    if fig == "3" and panel in "BC":
        m = re.match(r"(\w+) (N|strong) (content|first|second|PE)$", item)
        col = {"content": "content_consistent", "first": "first_both", "second": "second_both", "PE": "PE"}[m.group(3)]
        return float(DEC[(m.group(1), m.group(2))][col])
    if fig == "4" and panel == "A":
        m = re.match(r"P\(X\) (T|W) pooled (\w+)$", item)
        c = m.group(2)
        return (float(EST[(c, f"P(X) {m.group(1)} PERF")]["est"]) + float(EST[(c, f"P(X) {m.group(1)} REP")]["est"])) / 2
    if fig == "4" and panel == "B":
        m = re.match(r"T-W( lo| hi)? (\w+)$", item)
        return float(REC[(m.group(2), "T-W | pooled")][COL[(m.group(1) or "").strip()]])
    if fig == "4" and panel == "C":
        m = re.match(r"(\w+ - \w+) (T-W|lo|hi)$", item)
        return float(RCON[(m.group(1), "T-W | pooled")][{"T-W": "est", "lo": "lo", "hi": "hi"}[m.group(2)]])
    if fig == "S1":
        return float(EST[(panel, item)]["est"])
    if fig == "S2":
        m = re.match(r"(\w+) (PERF|REP) (pred|obs)$", item)
        r = BM[(m.group(1), m.group(2), "slope")]
        col = {"Identical: first-listed share": "first_E", "Near-identical: position effect": "PE_N",
               "Strongly differentiated: position effect": "PE_strong"}[panel]
        return float(r[f"{m.group(3)}_{col}"])
    return None


bad, n = [], 0
for r in csv.DictReader(open(DRAFT / "figures" / "plotted_values.csv")):
    n += 1
    try:
        e = expected(r["figure"], r["panel"], r["item"])
    except (KeyError, AttributeError) as ex:
        e = None
    if e is None or abs(float(r["value"]) - e) > 1e-9:
        bad.append((r["figure"], r["panel"], r["item"], r["value"], e))
print(f"checked {n} plotted values, {len(bad)} unmatched or different")
for b in bad[:40]:
    print("  ", b)
sys.exit(1 if bad else 0)
