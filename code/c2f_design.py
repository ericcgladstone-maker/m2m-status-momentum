"""C2 follow-up (C2F) manifest builder, draft 2026-12-11. Not frozen. Nothing here calls an API.

    python3 c2f_design.py    writes design/c2f_manifest.jsonl and design/c2f_execution_order.json

Prompts, labels, the request format, and the model are C2's (c2prompts, c2design._entry), unchanged.
Every request is decision ASSIGN, disclosure S0, for both record types (PERF, REP), in both display orders.

  Q  cue pairs           7 cells x 12 pairs x 2 records x 2 orders            336
  R  placement gradient  24 C2 cores x 4 offsets x 2 records x 2 orders        384
                                                                      total   720

Wording: each cue pair gets one of W1-W3 (4 per wording per cell, random). Each gradient core keeps its
C2 wording (8 cores per wording).
"""
from __future__ import annotations
import json
import random
from pathlib import Path

import c2design as D2
import c2f_stimuli as S

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261214
ORDER_SEED = 20261215
RECORDS = ["PERF", "REP"]
CELL = ("ASSIGN", "S0")


def c2_subset() -> list[dict]:
    pairs, wording, sub, _ = D2.assignments(D2.SEED)
    return [dict(pairs[k], wording=wording[pairs[k]["pair_id"]]) for k in sub]


def build(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    cue = S.select_cue_pairs(seed)
    grad = S.select_gradient(seed, c2_subset())
    wording = {}
    for cell in S.CELLS:
        ids = [p["pair_id"] for p in cue if p["cell"] == cell]
        ws = [D2.WORDINGS[i % 3] for i in range(len(ids))]
        rng.shuffle(ws)
        wording.update(zip(ids, ws))
    out = []
    for record in RECORDS:
        cell = (record,) + CELL
        ck = "-".join(cell)
        for p in cue:
            cues = {k: round(v, 4) for k, v in p.items() if k.startswith("d")}
            for o in ([0, 1], [1, 0]):
                out.append(D2._entry("Q", f"{ck}|{p['pair_id']}|{''.join(map(str, o))}", rng,
                                     [("X", p["X"]), ("Y", p["Y"])], o, cell, wording[p["pair_id"]],
                                     extra=dict(pair_id=p["pair_id"], cue_cell=p["cell"], C=p["C"], cues=cues)))
        for g in grad:
            for o in ([0, 1], [1, 0]):
                out.append(D2._entry("R", f"{ck}|{g['pair_id']}|{''.join(map(str, o))}", rng,
                                     [("U", g["U"]), ("D", g["D"])], o, cell, g["wording"],
                                     extra=dict(pair_id=g["pair_id"], c2_pair_id=g["c2_pair_id"],
                                                offset=g["offset"], C=g["C"])))
    return out


def execution_order(entries, seed: int = ORDER_SEED) -> list[str]:
    ids = [e["id"] for e in entries]
    random.Random(seed).shuffle(ids)
    return ids


def main():
    entries = build()
    path = ROOT / "design" / "c2f_manifest.jsonl"
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
    (ROOT / "design" / "c2f_execution_order.json").write_text(
        json.dumps(dict(seed=ORDER_SEED, order=execution_order(entries)), indent=0))
    print(f"{path.name}: {len(entries)} requests")


if __name__ == "__main__":
    main()
