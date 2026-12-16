"""C2 manifest builder (r3, 2026-12-11, after GPT Round 15). Not frozen.

    python3 c2design.py    writes design/c2_manifest.jsonl, design/c2_smoke_manifest.jsonl,
                           and design/c2_execution_order.json

All 288 cores are used, each at one level and with one wording (96 per wording, assigned
at random and held constant across every arm and cell). A cell is record (PERF, REP) x
decision (RELY, ASSIGN) x disclosure (S0, S1).

  A  mirror pair, late placement     288 cores x 8 cells x 2 orders                       4,608
  B  mirror triple (U, D, steady)    72-core subset x 8 cells, 6 orders balanced            576
  C  mirror pair, early placement    72-core subset x 4 S0 cells x 2 orders                 576
  D  monotone triple                 4 S0 cells x 3 wordings x 6 orders                      72
  E  calibration                     identical pairs: 72-core subset x 4 S0 cells           288
                                     identical flat triples: 3 levels x 4 S0 x 3 W x 6      216
  F  trade-off triple                one set of 30 triples x 8 cells x 3 wordings           720
                                     (same triples and histories in every cell, order rotated by wording)
  G  forecasts (separate requests)   72-core subset x 2 records x 2 disclosures             288
                                                                                    total 7,344
"""
from __future__ import annotations
import hashlib
import itertools
import json
import random
from pathlib import Path

import c2histories as H
import c2prompts as P

ROOT = Path(__file__).resolve().parent.parent
MODEL = "gpt-4.1-mini-2025-04-14"
SEED = 20261211
SMOKE_SEED = 20261212
ORDER_SEED = 20261213
RECORDS, DECISIONS, DISCLOSURES, WORDINGS = ["PERF", "REP"], ["RELY", "ASSIGN"], ["S0", "S1"], ["W1", "W2", "W3"]
CELLS = list(itertools.product(RECORDS, DECISIONS, DISCLOSURES))
S0_CELLS = [c for c in CELLS if c[2] == "S0"]
TYPES = [(L, d) for L in (70, 75, 80) for d in ("U", "D", "S")]
TYPE_NAMES = [f"{d}{L}" for L, d in TYPES]


def req_hash(e: dict) -> str:
    return hashlib.sha256(json.dumps(e["request"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _entry(arm, key, rng, histories, order, cell, wording, kind="choice", extra=None):
    """histories: (role, values) in canonical order. order: display permutation of their indexes."""
    record, decision, disclosure = cell
    labels = rng.sample(P.LABELS, len(histories))
    rows = {labels[i]: histories[i][1] for i in range(len(histories))}
    shown = [labels[i] for i in order]
    if kind == "choice":
        user = P.build_choice(rows, shown, record, decision, disclosure, wording)
    else:
        user = P.build_forecast(rows, shown, record, disclosure, wording)
    return dict(id=f"{arm}|{key}", block=arm, response_type=kind, candidates=shown,
                roles={labels[i]: histories[i][0] for i in range(len(histories))},
                record=record, decision=decision, disclosure=disclosure, wording=wording,
                display_order=[histories[i][0] for i in order], **(extra or {}),
                request=P.request(MODEL, user))


def _balanced(n: int, k: int, rng) -> list[list[int]]:
    perms = list(itertools.permutations(range(k)))
    seq = [list(perms[i % len(perms)]) for i in range(n)]
    rng.shuffle(seq)
    return seq


def _tradeoff_triples(rng) -> list[tuple]:
    """30 distinct triples from ten random partitions of the 9 types (each type exactly 10 times),
    resampled until every one of the 36 type pairs co-occurs at least once and at most 4 times."""
    while True:
        out: list[tuple] = []
        while len(out) < 30:
            t = list(range(9))
            rng.shuffle(t)
            part = [tuple(sorted(t[i:i + 3])) for i in (0, 3, 6)]
            if not any(x in out for x in part):
                out.extend(part)
        cnt = {pr: 0 for pr in itertools.combinations(range(9), 2)}
        for tri in out:
            for pr in itertools.combinations(tri, 2):
                cnt[pr] += 1
        if min(cnt.values()) >= 1 and max(cnt.values()) <= 4:
            return out


def assignments(seed: int = SEED):
    """Pairs, per-core wording (96 each), and the 72-core subset (24 per wording)."""
    rng = random.Random(seed)
    pairs = H.sample_pairs(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    wording = {pairs[k]["pair_id"]: WORDINGS[i % 3] for i, k in enumerate(idx)}
    sub = []
    for w in WORDINGS:
        ks = [k for k in range(len(pairs)) if wording[pairs[k]["pair_id"]] == w]
        sub += rng.sample(ks, 24)
    return pairs, wording, sorted(sub), rng


def build(seed: int = SEED) -> list[dict]:
    pairs, wording, sub, rng = assignments(seed)
    out = []
    tris = _tradeoff_triples(rng)
    f_hists = [[(TYPE_NAMES[t], H.tradeoff_type(*TYPES[t], rng)) for t in tri] for tri in tris]
    f_base = _balanced(30, 3, rng)
    for cell in CELLS:
        ck = "-".join(cell)
        for p in pairs:                                                           # A
            for o in ([0, 1], [1, 0]):
                out.append(_entry("A", f"{ck}|{p['pair_id']}|{''.join(map(str, o))}", rng,
                                  [("U", p["up"]), ("D", p["down"])], o, cell, wording[p["pair_id"]],
                                  extra=dict(pair_id=p["pair_id"], C=p["C"])))
        for w in WORDINGS:                                                        # B
            ks = [k for k in sub if wording[pairs[k]["pair_id"]] == w]
            for k, o in zip(ks, _balanced(len(ks), 3, rng)):
                p = pairs[k]
                out.append(_entry("B", f"{ck}|{p['pair_id']}", rng,
                                  [("U", p["up"]), ("D", p["down"]), ("S", H.flat(p["C"]))], o, cell, w,
                                  extra=dict(pair_id=p["pair_id"], C=p["C"])))
        for wi, w in enumerate(WORDINGS):                                         # F
            for i, tri in enumerate(tris):
                o = f_base[i][wi:] + f_base[i][:wi]
                out.append(_entry("F", f"{ck}|{w}|t{i:02d}", rng, f_hists[i], o, cell, w,
                                  extra=dict(types=[TYPE_NAMES[t] for t in tri], triple=i)))
    for cell in S0_CELLS:
        ck = "-".join(cell)
        for k in sub:                                                             # C
            p = pairs[k]
            for o in ([0, 1], [1, 0]):
                out.append(_entry("C", f"{ck}|{p['pair_id']}|{''.join(map(str, o))}", rng,
                                  [("U", p["up_early"]), ("D", p["down_early"])], o, cell, wording[p["pair_id"]],
                                  extra=dict(pair_id=p["pair_id"], C=p["C"])))
        for w in WORDINGS:                                                        # D
            for j, o in enumerate(itertools.permutations(range(3))):
                out.append(_entry("D", f"{ck}|{w}|o{j}", rng,
                                  [("U", H.MONO["up"]), ("D", H.MONO["down"]), ("S", H.MONO["steady"])], list(o), cell, w))
        for k in sub:                                                             # E pairs
            p = pairs[k]
            out.append(_entry("E", f"pair|{ck}|{p['pair_id']}", rng, [("X1", p["up"]), ("X2", p["up"])],
                              [0, 1], cell, wording[p["pair_id"]], extra=dict(pair_id=p["pair_id"], calib="pair")))
        for L in (65, 75, 85):                                                    # E triples
            for w in WORDINGS:
                for j in range(6):
                    out.append(_entry("E", f"triple|{ck}|{L}|{w}|r{j}", rng,
                                      [("X1", H.flat(L)), ("X2", H.flat(L)), ("X3", H.flat(L))], [0, 1, 2], cell, w,
                                      extra=dict(calib="triple", C=L)))
    for record in RECORDS:                                                        # G
        for disclosure in DISCLOSURES:
            for n, k in enumerate(sub):
                p = pairs[k]
                o = [0, 1] if n % 2 == 0 else [1, 0]
                out.append(_entry("G", f"{record}-{disclosure}|{p['pair_id']}", rng,
                                  [("U", p["up"]), ("D", p["down"])], o, (record, None, disclosure),
                                  wording[p["pair_id"]], kind="forecast", extra=dict(pair_id=p["pair_id"], C=p["C"])))
    return out


def build_smoke(seed: int = SMOKE_SEED) -> list[dict]:
    """Behavioral validation with its own seed and labels. Never analyzed with study data.
    30 comprehension items and 44 coverage requests (one per arm x cell), wording assigned explicitly."""
    rng = random.Random(seed)
    pairs = H.sample_pairs(SEED)
    out = []
    j = 0
    for item in ("last", "mean", "recent"):
        for record in RECORDS:
            for r in range(3):
                hist = H.COMPREHENSION[j % len(H.COMPREHENSION)]
                other = H.COMPREHENSION[(j + 1) % len(H.COMPREHENSION)]
                w = WORDINGS[j % 3]
                j += 1
                labs = rng.sample(P.LABELS, 2)
                rows = {labs[0]: hist, labs[1]: other}
                shown = labs if r % 2 == 0 else labs[::-1]
                expect = {"last": hist[-1], "mean": round(sum(hist) / len(hist)),
                          "recent": "HIGHER" if hist[-1] > hist[-3] else "LOWER" if hist[-1] < hist[-3] else "SAME"}[item]
                out.append(dict(id=f"K|{item}|{record}|{r}", block="K", item=item,
                                response_type="number" if item != "recent" else "choice",
                                candidates=None if item != "recent" else ["HIGHER", "SAME", "LOWER"], expect=expect,
                                request=P.request(MODEL, P.build_comprehension(item, rows, shown, labs[0], record, w))))
    for n in range(6):                                  # role: 3 ASSIGN, 3 RELY, correct position rotated over A-D
        dec, w = ("ASSIGN", "RELY")[n % 2], WORDINGS[n % 3]
        rot = (P.ROLE_ORDER.index(dec) - n % 4) % 4      # puts the correct option at position n % 4
        opts = P.role_options(rot)
        out.append(dict(id=f"K|role|{dec}|{n}", block="K", item="role", decision=dec, response_type="choice",
                        candidates=["A", "B", "C", "D"], expect="ABCD"[opts.index(dec)],
                        request=P.request(MODEL, P.build_comprehension("role", None, None, None, "PERF", w,
                                                                        rotate=rot, decision=dec))))
    for n, (record, w) in enumerate(itertools.product(RECORDS, WORDINGS)):   # process (NO) and stationary (YES)
        item = ("process", "stationary")[n % 2]
        p = pairs[rng.randrange(len(pairs))]
        labs = rng.sample(P.LABELS, 2)
        rows = {labs[0]: p["up"], labs[1]: p["down"]}
        out.append(dict(id=f"K|{item}|{record}|{w}", block="K", item=item, response_type="choice",
                        candidates=["YES", "NO"], expect="NO" if item == "process" else "YES",
                        request=P.request(MODEL, P.build_comprehension(item, rows, labs, labs[n % 2], record, w))))
    # Coverage: one request per arm x cell, wording rotated so that every record x decision
    # combination appears under every wording somewhere in the smoke test.
    tris = _tradeoff_triples(rng)
    spec = ([("A", c) for c in CELLS] + [("B", c) for c in CELLS] + [("C", c) for c in S0_CELLS]
            + [("D", c) for c in S0_CELLS] + [("Ep", c) for c in S0_CELLS] + [("Et", c) for c in S0_CELLS]
            + [("F", c) for c in CELLS] + [("G", (r, None, d)) for r in RECORDS for d in DISCLOSURES])
    perms3 = list(itertools.permutations(range(3)))
    for n, (arm, cell) in enumerate(spec):
        w = WORDINGS[n % 3]
        p = pairs[rng.randrange(len(pairs))]
        key = f"SMOKE|{arm}|{'-'.join(str(x) for x in cell)}"
        two = [n % 2, 1 - n % 2]
        if arm == "A":
            e = _entry("A", key, rng, [("U", p["up"]), ("D", p["down"])], two, cell, w)
        elif arm == "B":
            e = _entry("B", key, rng, [("U", p["up"]), ("D", p["down"]), ("S", H.flat(p["C"]))], list(perms3[n % 6]), cell, w)
        elif arm == "C":
            e = _entry("C", key, rng, [("U", p["up_early"]), ("D", p["down_early"])], two, cell, w)
        elif arm == "D":
            e = _entry("D", key, rng, [("U", H.MONO["up"]), ("D", H.MONO["down"]), ("S", H.MONO["steady"])],
                       list(perms3[n % 6]), cell, w)
        elif arm == "Ep":
            e = _entry("E", key, rng, [("X1", p["up"]), ("X2", p["up"])], [0, 1], cell, w)
        elif arm == "Et":
            e = _entry("E", key, rng, [("X1", H.flat(75)), ("X2", H.flat(75)), ("X3", H.flat(75))], [0, 1, 2], cell, w)
        elif arm == "F":
            tri = tris[n % 30]
            e = _entry("F", key, rng, [(TYPE_NAMES[t], H.tradeoff_type(*TYPES[t], rng)) for t in tri], [0, 1, 2], cell, w)
        else:
            e = _entry("G", key, rng, [("U", p["up"]), ("D", p["down"])], two, cell, w, kind="forecast")
        e["id"] = key
        out.append(e)
    return out


def execution_order(entries: list[dict], seed: int = ORDER_SEED, n_shards: int = 8) -> list[str]:
    """Recorded random execution permutation of manifest ids, balanced across shards.
    Requests are grouped by arm and cell, shuffled within group, and dealt round-robin to
    shards. Each shard's list is shuffled, and the shards are interleaved, so that shard i
    is positions i, i + n, i + 2n, ... of the returned order."""
    rng = random.Random(seed)
    groups: dict = {}
    for e in entries:
        groups.setdefault((e["block"], e["record"], e["decision"], e["disclosure"]), []).append(e["id"])
    shards = [[] for _ in range(n_shards)]
    k = 0
    for g in sorted(groups, key=str):
        ids = groups[g]
        rng.shuffle(ids)
        for i in ids:
            shards[k % n_shards].append(i)
            k += 1
    for sh in shards:
        rng.shuffle(sh)
    assert len({len(sh) for sh in shards}) == 1, "manifest size must be divisible by the shard count"
    return [sh[j] for j in range(len(shards[0])) for sh in shards]


def main():
    main_m, smoke_m = build(), build_smoke()
    for name, entries in (("c2_manifest", main_m), ("c2_smoke_manifest", smoke_m)):
        path = ROOT / "design" / f"{name}.jsonl"
        path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
        print(f"{path.name}: {len(entries)} requests")
    (ROOT / "design" / "c2_execution_order.json").write_text(
        json.dumps(dict(seed=ORDER_SEED, order=execution_order(main_m)), indent=0))
    print("c2_execution_order.json written")


if __name__ == "__main__":
    main()
