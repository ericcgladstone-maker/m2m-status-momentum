"""C2 history generator (r3, 2026-12-11, after GPT Round 15). Not frozen.

Records have 11 blocks on a 5-point grid (each value is a whole count out of 20).

Cores. A core is seven deviations d = (d1..d7) from a level C, built from three distinct
magnitudes a, b, c in {5, 10, 15, 20}: the multiset {-a, -b, -c, +a, +b, +c, 0}. The last
three positions hold two of the negative deviations in ascending order, then 0
(d5 < d6 < d7 = 0). The first four positions hold a permutation of the remaining four
values. Count: C(4,3) x C(3,2) x 4! = 288 cores.

Because the multiset is symmetric about zero, Up = C + d and Down = C - d contain exactly
the same values. Up ends with two upward moves into C, and Down with two downward moves.

Placement. LATE: four blocks at C, then the core in blocks 5-11 (arms A, B, E, F, G).
EARLY: one block at C, the same core in blocks 2-8, then three blocks at C (arm C).
Both start and end at C, and EARLY is a three-block displacement of LATE.

Level. Each core gets one level C, drawn with a recorded seed from the feasible levels
{60, ..., 85} that keep every value within [50, 95].
"""
from __future__ import annotations
import itertools
import random
from statistics import mean, pvariance

N_BLOCKS = 11
CORE_LEN = 7
GRID = 5
LEVELS = list(range(60, 90, 5))
LO, HI = 50, 95
MAGS = [5, 10, 15, 20]


def cores() -> list[tuple[int, ...]]:
    out = []
    for trio in itertools.combinations(MAGS, 3):
        for tail in itertools.combinations(trio, 2):                    # magnitudes of the two final negatives
            d5, d6 = sorted((-tail[0], -tail[1]))                     # d5 < d6 < 0
            rest = [m for m in trio] + [-m for m in trio if m not in tail]
            for head in sorted(set(itertools.permutations(rest))):
                out.append(tuple(head) + (d5, d6, 0))
    return out


def place(core, C, where: str, sign: int) -> list[int]:
    seg = [C + sign * d for d in core]
    if where == "late":
        return [C] * (N_BLOCKS - CORE_LEN) + seg
    return [C] + seg + [C] * (N_BLOCKS - CORE_LEN - 1)


def feasible_levels(core) -> list[int]:
    m = max(abs(d) for d in core)
    return [C for C in LEVELS if C - m >= LO and C + m <= HI]


def sample_pairs(seed: int) -> list[dict]:
    """Every core once, at one randomly drawn feasible level."""
    rng = random.Random(seed)
    pairs = []
    for k, core in enumerate(cores()):
        C = rng.choice(feasible_levels(core))
        pairs.append(dict(pair_id=f"h{k:03d}", core=list(core), C=C,
                          up=place(core, C, "late", +1), down=place(core, C, "late", -1),
                          up_early=place(core, C, "early", +1), down_early=place(core, C, "early", -1)))
    return pairs


def flat(C) -> list[int]:
    return [C] * N_BLOCKS


MONO = dict(up=[55, 55, 55, 60, 65, 70, 75, 75, 75, 75, 75],
            down=[95, 95, 95, 90, 85, 80, 75, 75, 75, 75, 75], steady=flat(75))

# Comprehension-only histories: first value, mean, and final value all differ.
COMPREHENSION = [
    [60, 65, 70, 80, 75, 85, 90, 80, 70, 75, 85],
    [90, 85, 75, 70, 80, 65, 60, 70, 75, 65, 70],
    [70, 80, 85, 75, 90, 85, 80, 70, 65, 60, 75],
    [55, 60, 70, 65, 75, 70, 85, 80, 90, 85, 80],
]


def tradeoff_type(level: int, direction: str, rng: random.Random) -> list[int]:
    """Trade-off candidate: a random core with |d| <= 15 around its own level (values 55-95 for L in 70-80)."""
    if direction == "S":
        return flat(level)
    core = rng.choice([c for c in cores() if max(abs(d) for d in c) <= 15])
    return place(core, level, "late", +1 if direction == "U" else -1)


def check_pair(p: dict) -> list[str]:
    """Every invariant asserted for both members of the pair, under both placements."""
    errs = []
    C = p["C"]
    for tag, a, b in (("late", p["up"], p["down"]), ("early", p["up_early"], p["down_early"])):
        for nm, h in (("up", a), ("down", b)):
            if len(h) != N_BLOCKS:
                errs.append(f"{tag} {nm}: length")
            if h[0] != C or h[-1] != C:
                errs.append(f"{tag} {nm}: endpoints")
            if mean(h) != C:
                errs.append(f"{tag} {nm}: mean")
            if any(v % GRID or not LO <= v <= HI for v in h):
                errs.append(f"{tag} {nm}: grid or range")
        if sorted(a) != sorted(b):
            errs.append(f"{tag}: value multisets differ")
        if pvariance(a) != pvariance(b):
            errs.append(f"{tag}: variance")
    u, d = p["up"], p["down"]
    if not (u[-3] < u[-2] < u[-1] and d[-3] > d[-2] > d[-1]):
        errs.append("late: recent direction")
    if u[:4] != [C] * 4 or d[:4] != [C] * 4:
        errs.append("late: leading plateau")
    ue, de = p["up_early"], p["down_early"]
    if not (ue[5] < ue[6] < ue[7] and de[5] > de[6] > de[7]):
        errs.append("early: displaced direction")
    if ue[8:] != [C] * 3 or de[8:] != [C] * 3:
        errs.append("early: trailing plateau")
    if u[4:] != ue[1:8] or d[4:] != de[1:8]:
        errs.append("early is not a three-block displacement of late")
    return errs
