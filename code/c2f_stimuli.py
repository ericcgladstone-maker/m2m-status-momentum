"""C2 follow-up (C2F) stimuli, draft 2026-12-11. Not frozen. Nothing here calls an API.

Two components.

CUE PAIRS. Every record has 11 blocks: blocks 1-4 and 11 at a level C, and blocks 5-10 a permutation of
six deviations {-a, -b, -c, +a, +b, +c} with a = 5 and b, c from {10, 15, 20}. The two records of a pair
are different permutations of the same six deviations, so they hold identical values (mean, variance,
highest and lowest value, and every count above or below a threshold are equal over the whole record).
Record X ends with a final move UP into C (block 10 = C - 5) and record Y with a final move DOWN into C
(block 10 = C + 5). Terminal direction is therefore defined by the final move only, and it always comes
with a 10-point difference at block 10 in Y's favor. That pairing is forced by the shared final value.

Cue differences are X minus Y:
    dslope  least-squares slope over 11 blocks (points per block)
    dpeak   block of the highest value (positive: X peaks later)
    dlast3  mean of blocks 9-11
    drw     recency-weighted mean, weights .78^(11-t) (descriptive only: r = .99 with dslope at fixed placement)
Nuisance diagnostics: dsd3, dsd5 (SD of the last 3 and 5 blocks; permutation pairs, unlike mirror pairs,
can differ in local dispersion), dtrough.

Cells (targets on X minus Y; each cell draws PAIRS_PER_CELL pairs):
    AY  C2 configuration      trend, peak, and recent window all favor Y (the record falling at the end)
    AX  reversed C2           trend, peak, and recent window all favor X (the record rising at the end)
    N   neutral               trend ~0, same peak block, same trough block, equal last-3 mean
    T   trend vs window       trend favors X (+0.4 to +0.8), same peak block, last-3 mean favors Y (<= -1.6)
    W   window only           last-3 mean favors X (>= +3.3), trend ~0, same peak block
    PX  later peak in X       X peaks >= 2 blocks later, trend ~0, |dlast3| <= 1.7
    PY  later peak in Y       Y peaks >= 2 blocks later, trend ~0, |dlast3| <= 1.7
        (A 3-block minimum is infeasible for PY: only 4 distinct Y records satisfy it, because a late peak in
        the record falling at the end nearly always brings a trend advantage with it.)

PLACEMENT GRADIENT. C2 mirror pairs (c2histories cores and levels) placed with the 7-block core
ending at block 11 - k for k = 0, 1, 2, 3, padded with C. k = 0 is C2's late placement (arm A) and
k = 3 its early placement (arm C). The slope and peak-block differences are the same at every k
(equal means), so a pure trend or peak-timing account predicts no change with k, and a recency-weighted
account predicts a decline. k = 0 alone carries a terminal move.
"""
from __future__ import annotations
import itertools
import random
from statistics import mean, pvariance

import numpy as np

import c2histories as H

N_BLOCKS = 11
MAGSETS = [(5, 10, 15), (5, 10, 20), (5, 15, 20)]
LO, HI = 50, 95
LEVELS = {m: [C for C in range(60, 90, 5) if C - max(m) >= LO and C + max(m) <= HI] for m in MAGSETS}
LAMBDA = 0.78
PAIRS_PER_CELL = 12
NUISANCE_MAX = 2.5          # preferred bound on |dsd3| and |dsd5|
OFFSETS = [0, 1, 2, 3]
GRADIENT_CORES = 24
_T = np.arange(N_BLOCKS)

CELLS = {
    "AY": lambda d: d["dslope"] <= -1.0 and d["dpeak"] <= -3 and d["dlast3"] <= -3.3,
    "AX": lambda d: d["dslope"] >= 1.0 and d["dpeak"] >= 3 and d["dlast3"] >= 3.3,
    "N": lambda d: abs(d["dslope"]) <= 0.1 and d["dpeak"] == 0 and d["dtrough"] == 0 and abs(d["dlast3"]) < 0.1,
    "T": lambda d: 0.4 <= d["dslope"] <= 0.8 and d["dpeak"] == 0 and d["dlast3"] <= -1.6,
    "W": lambda d: d["dlast3"] >= 3.3 and abs(d["dslope"]) <= 0.15 and d["dpeak"] == 0,
    "PX": lambda d: d["dpeak"] >= 2 and abs(d["dslope"]) <= 0.15 and abs(d["dlast3"]) <= 1.7,
    "PY": lambda d: d["dpeak"] <= -2 and abs(d["dslope"]) <= 0.15 and abs(d["dlast3"]) <= 1.7,
}


def rw(x, lam: float = LAMBDA) -> float:
    w = lam ** np.arange(N_BLOCKS - 1, -1, -1)
    return float((w * np.asarray(x, float)).sum() / w.sum())


def features(x) -> dict:
    x = np.asarray(x, float)
    return dict(slope=float(np.polyfit(_T, x, 1)[0]), peak=int(np.argmax(x)) + 1, trough=int(np.argmin(x)) + 1,
                rw=rw(x), last3=float(x[-3:].mean()), sd3=float(x[-3:].std()), sd5=float(x[-5:].std()))


def cue_diff(x, y) -> dict:
    fx, fy = features(x), features(y)
    return {"d" + k: fx[k] - fy[k] for k in fx}


def record(mags, perm, C) -> list[int]:
    return [C] * 4 + [C + d for d in perm] + [C]


def candidates() -> dict[str, list[dict]]:
    """Every (X, Y) permutation pair, at every feasible level, sorted into the cells it satisfies."""
    out = {c: [] for c in CELLS}
    for mags in MAGSETS:
        devs = [-m for m in mags] + list(mags)
        perms = sorted(set(itertools.permutations(devs)))
        xs = [p for p in perms if p[-1] == -5]
        ys = [p for p in perms if p[-1] == 5]
        for px in xs:
            for py in ys:
                d = cue_diff(record(mags, px, 75), record(mags, py, 75))   # cue differences do not depend on C
                for c, rule in CELLS.items():
                    if rule(d):
                        out[c].append(dict(mags=mags, px=px, py=py, **d))
    return out


def select_cue_pairs(seed: int) -> list[dict]:
    """PAIRS_PER_CELL pairs per cell. Preference for |dsd3|, |dsd5| <= NUISANCE_MAX; value sets taken in
    rotation; no permutation used twice in the study; level drawn per pair from the feasible levels."""
    rng = random.Random(seed)
    cand = candidates()
    used: set = set()
    out = []
    for cell in CELLS:
        pool = cand[cell]
        good = [p for p in pool if abs(p["dsd3"]) <= NUISANCE_MAX and abs(p["dsd5"]) <= NUISANCE_MAX]
        if len(good) >= 3 * PAIRS_PER_CELL:
            pool = good
        by_mags = {m: [p for p in pool if p["mags"] == m] for m in MAGSETS}
        for m in by_mags:
            rng.shuffle(by_mags[m])
        order = [m for m in MAGSETS if by_mags[m]]
        got, k = [], 0
        while len(got) < PAIRS_PER_CELL:
            if not any(by_mags[m] for m in order):
                raise RuntimeError(f"cell {cell}: only {len(got)} usable pairs")
            m = order[k % len(order)]
            k += 1
            while by_mags[m]:
                p = by_mags[m].pop()
                if (m, p["px"]) in used or (m, p["py"]) in used:
                    continue
                used |= {(m, p["px"]), (m, p["py"])}
                got.append(p)
                break
        for i, p in enumerate(got):
            C = rng.choice(LEVELS[p["mags"]])
            out.append(dict(pair_id=f"{cell}{i:02d}", cell=cell, C=C, mags=list(p["mags"]),
                            X=record(p["mags"], p["px"], C), Y=record(p["mags"], p["py"], C),
                            **{k: v for k, v in p.items() if k.startswith("d")}))
    return out


def place_offset(core, C, sign: int, k: int) -> list[int]:
    """7-block core ending at block 11 - k, preceded by 4 - k blocks at C and followed by k blocks at C."""
    seg = [C + sign * d for d in core]
    return [C] * (N_BLOCKS - 7 - k) + seg + [C] * k


def select_gradient(seed: int, c2_subset: list[dict]) -> list[dict]:
    """GRADIENT_CORES C2 pairs drawn from C2's 72-core subset (8 per C2 wording), each at every offset."""
    rng = random.Random(seed + 1)
    chosen = []
    for w in ("W1", "W2", "W3"):
        ks = [p for p in c2_subset if p["wording"] == w]
        chosen += rng.sample(ks, GRADIENT_CORES // 3)
    out = []
    for p in chosen:
        for k in OFFSETS:
            U, D = place_offset(p["core"], p["C"], +1, k), place_offset(p["core"], p["C"], -1, k)
            out.append(dict(pair_id=f"{p['pair_id']}k{k}", c2_pair_id=p["pair_id"], offset=k, C=p["C"],
                            wording=p["wording"], U=U, D=D, **{"later_high_minus_other_" + a: b
                                                              for a, b in cue_diff(D, U).items()}))
    return out


def check_cue_pair(p: dict) -> list[str]:
    errs = []
    X, Y, C = p["X"], p["Y"], p["C"]
    for nm, h in (("X", X), ("Y", Y)):
        if len(h) != N_BLOCKS or h[:4] != [C] * 4 or h[-1] != C:
            errs.append(f"{nm}: shape")
        if mean(h) != C:
            errs.append(f"{nm}: mean")
        if any(v % 5 or not LO <= v <= HI for v in h):
            errs.append(f"{nm}: grid or range")
    if sorted(X) != sorted(Y) or pvariance(X) != pvariance(Y):
        errs.append("value multisets differ")
    if not (X[9] == C - 5 and Y[9] == C + 5):
        errs.append("final move")
    if not CELLS[p["cell"]](cue_diff(X, Y)):
        errs.append("cell rule")
    return errs


def check_gradient(g: dict) -> list[str]:
    errs = []
    U, D, C, k = g["U"], g["D"], g["C"], g["offset"]
    if sorted(U) != sorted(D) or U[0] != C or U[-1] != C or D[0] != C or D[-1] != C or mean(U) != C:
        errs.append("values or endpoints")
    if k and (U[-k:] != [C] * k or D[-k:] != [C] * k):
        errs.append("trailing plateau")
    return errs
