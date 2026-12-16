"""C2X cross-model replication: request set (2026-12-12). Not frozen.

    python3 c2x_design.py     writes design/c2x_manifest.jsonl and design/c2x_execution_order.json

Every request reuses an original ASSIGN-S0 request exactly as gpt-4.1-mini received it
(system and user messages, labels, display order). Only the provider envelope changes, in
c2x_transports.py. Components (Eric's authorization 2026-12-12):

  MA  C2 arm A mirror pairs, late placement: 48 of 288 cores (see the selection rule below),
      both records, both orders                                                          192
  Q   C2F cue cells AY, AX, T, W, N: all pairs, both records, both orders                240
  R   C2F placement gradient: 24 cores x offsets 0-3, both records, both orders          384
  E   C2 identical pairs: 48 of 72 per record (one request each, original labels)         96
  RP  repeat block: 96 of the 912 above, resent unchanged                                 96
                                                                                  total 1,008
Core selection for MA: the 288 cores are sorted by |dslope| (slope of the D record minus slope
of the U record in the PERF table, OLS on blocks 1-11), cut into 48 consecutive bins of 6, and
one core per bin is drawn with SEED. The same core is used for both records.
"""
from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261212
OUT = ROOT / "design" / "c2x_manifest.jsonl"
ORDER = ROOT / "design" / "c2x_execution_order.json"
T = np.arange(11)


def load(name):
    return [json.loads(l) for l in open(ROOT / "design" / name)]


def assign_s0(e):
    return (e["response_type"] == "choice" and len(e["candidates"]) == 2
            and e["decision"] == "ASSIGN" and e["disclosure"] == "S0")


def table(e):
    rows = {}
    for line in e["request"]["messages"][-1]["content"].splitlines():
        p = [s.strip() for s in line.split("|")]
        if len(p) == 12 and p[0] in e["candidates"]:
            rows[p[0]] = np.array([float(x) for x in p[1:]])
    return rows


def dslope(e, r1, r2):
    inv = {v: k for k, v in e["roles"].items()}
    tb = table(e)
    return float(np.polyfit(T, tb[inv[r1]], 1)[0] - np.polyfit(T, tb[inv[r2]], 1)[0])


def select_cores(a_perf, rng):
    by_core = {}
    for e in a_perf:
        by_core.setdefault(e["pair_id"], e)
    ranked = sorted(by_core, key=lambda c: (abs(dslope(by_core[c], "D", "U")), c))
    assert len(ranked) == 288
    return sorted(rng.choice(ranked[i:i + 6]) for i in range(0, 288, 6))


def build():
    rng = random.Random(SEED)
    c2 = [e for e in load("c2_manifest.jsonl") if assign_s0(e)]
    c2f = [e for e in load("c2f_manifest.jsonl") if assign_s0(e)]
    cores = select_cores([e for e in c2 if e["block"] == "A" and e["record"] == "PERF"], rng)
    out = []

    def add(e, comp, src):
        x = dict(e)
        x["id"] = f"{comp}|{e['id']}"
        x["component"], x["source_study"], x["source_id"] = comp, src, e["id"]
        out.append(x)

    for e in c2:
        if e["block"] == "A" and e["pair_id"] in cores:
            add(e, "MA", "c2")
    for e in c2f:
        if e["block"] == "Q" and e["cue_cell"] in ("AY", "AX", "T", "W", "N"):
            add(e, "Q", "c2f")
        elif e["block"] == "R":
            add(e, "R", "c2f")
    for rec in ("PERF", "REP"):
        pool = sorted((e for e in c2 if e["block"] == "E" and e["record"] == rec), key=lambda e: e["id"])
        assert len(pool) == 72
        for e in sorted(rng.sample(pool, 48), key=lambda e: e["id"]):
            add(e, "E", "c2")
    base = list(out)
    assert len(base) == 912, len(base)
    for e in sorted(rng.sample(base, 96), key=lambda e: e["id"]):
        x = dict(e)
        x["id"] = "RP|" + e["id"]
        x["component"], x["repeat_of"] = "RP", e["id"]
        out.append(x)
    assert len(out) == 1008 and len({e["id"] for e in out}) == 1008
    order = [e["id"] for e in out]
    rng.shuffle(order)
    return out, order, cores


def main():
    out, order, cores = build()
    with open(OUT, "w") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    ORDER.write_text(json.dumps({"seed": SEED, "cores_MA": cores, "order": order}, indent=0))
    print(len(out), "requests;", hashlib.sha256(OUT.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
