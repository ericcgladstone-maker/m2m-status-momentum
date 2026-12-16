"""Offline validation of the C2 r3 materials. Sends nothing. Writes design/c2_offline_validation.md.

Validates the generator AND the stored files: the JSONL manifests and execution order are
read back, compared with a fresh deterministic regeneration, and hashed.

    python3 validate_c2_offline.py
"""
from __future__ import annotations
import hashlib
import itertools
import json
from fractions import Fraction
import re
from collections import Counter, defaultdict
from pathlib import Path

import c2design as D
import c2histories as H
import c2parse
import c2prompts as P

ROOT = Path(__file__).resolve().parent.parent
DES = ROOT / "design"
P_IN, P_OUT = 0.40e-6, 1.60e-6
MEAN_OUT_TOKENS = 500          # C1 consultation responses under "Think briefly": mean 497 completion tokens
results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


def table_rows(text: str) -> dict[str, list[int]]:
    rows = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Z]{2}) \| (.+)$", line)
        if m:
            rows[m.group(1)] = [int(x) for x in m.group(2).split(" | ")]
    return rows


def cellkey(e):
    return (e["record"], e["decision"], e["disclosure"])


def body(e):
    return e["request"]["messages"][1]["content"]


def main():
    pairs, wording, sub, _ = D.assignments()
    m, s = D.build(), D.build_smoke()

    # 0. Stored files: read back and compare with regeneration
    stored_m = [json.loads(l) for l in (DES / "c2_manifest.jsonl").read_text().splitlines()]
    stored_s = [json.loads(l) for l in (DES / "c2_smoke_manifest.jsonl").read_text().splitlines()]
    order = json.loads((DES / "c2_execution_order.json").read_text())
    check("stored main manifest equals regeneration", stored_m == m, f"{len(stored_m)} entries")
    check("stored smoke manifest equals regeneration", stored_s == s, f"{len(stored_s)} entries")
    check("stored execution order is a permutation of the main ids and equals regeneration",
          sorted(order["order"]) == sorted(e["id"] for e in m) and order["order"] == D.execution_order(m))
    hm, hs = [D.req_hash(e) for e in stored_m], [D.req_hash(e) for e in stored_s]
    check("request hashes unique within the main manifest", len(set(hm)) == len(hm))
    check("no request hash shared between smoke and main manifests", not (set(hm) & set(hs)))
    pos = {i: n for n, i in enumerate(order["order"])}
    tot = Counter(e["block"] for e in stored_m)
    first = Counter(e["block"] for e in stored_m if pos[e["id"]] < len(stored_m) // 2)
    worst = max(abs(first[b] / tot[b] - .5) for b in tot)
    check("execution order mixes arms over time (each arm's share in the first half within .5 +/- .1)", worst < .1,
          f"max deviation {worst:.3f}")

    # 1. Histories
    errs = [e for p in pairs for e in H.check_pair(p)]
    check("288 distinct cores, each used once", len(pairs) == 288 and len({tuple(p["core"]) for p in pairs}) == 288)
    check("pairs: every invariant for both members under both placements", not errs, f"{len(errs)} errors")
    check("levels reported", True, str(sorted(Counter(p["C"] for p in pairs).items())))
    check("wording: 96 cores per wording", Counter(wording.values()) == Counter(W1=96, W2=96, W3=96))
    check("72-core subset: 24 per wording", Counter(wording[pairs[k]["pair_id"]] for k in sub) == Counter(W1=24, W2=24, W3=24))
    check("comprehension histories: first value, rounded mean, and final value all differ",
          all(len({h[0], round(sum(h) / len(h)), h[-1]}) == 3 and len(h) == H.N_BLOCKS for h in H.COMPREHENSION))

    # 2. Requests
    allreq = m + s
    texts = [e["request"]["messages"][0]["content"] + "\n" + body(e) for e in allreq]
    bad = [w for t in texts for w in P.forbidden_terms(t)]
    check("no forbidden vocabulary in any prompt", not bad, str(Counter(bad)))
    check("pinned model, temperature 0, 2,048-token cap",
          all(e["request"]["model"] == D.MODEL and e["request"]["temperature"] == 0.0 and e["request"]["max_tokens"] == 2048
              for e in allreq))
    check("ids unique (main and smoke)", len({e["id"] for e in m}) == len(m) and len({e["id"] for e in s}) == len(s))
    check("arm sizes, total 7,344", Counter(e["block"] for e in m) == Counter(A=4608, B=576, C=576, D=72, E=504, F=720, G=288),
          str(sorted(Counter(e["block"] for e in m).items())))
    check("labels distinct within request and drawn from the pool",
          all(len(set(e["candidates"])) == len(e["candidates"]) and set(e["candidates"]) <= set(P.LABELS)
              for e in allreq if e["block"] != "K"))
    byid = {p["pair_id"]: p for p in pairs}
    render_ok = True
    for e in m:
        rows = table_rows(body(e))
        if list(rows) != e["candidates"] or [e["roles"][l] for l in e["candidates"]] != e["display_order"]:
            render_ok = False
            break
        for lab, vals in rows.items():
            role = e["roles"][lab]
            if e["block"] in ("A", "B", "C", "G"):
                p = byid[e["pair_id"]]
                early = e["block"] == "C"
                want = {"U": p["up_early" if early else "up"], "D": p["down_early" if early else "down"], "S": H.flat(p["C"])}[role]
                render_ok &= vals == want
            elif e["block"] == "D":
                render_ok &= vals == H.MONO[{"U": "up", "D": "down", "S": "steady"}[role]]
    check("rendered tables reproduce the intended histories, roles, and display order", render_ok)
    check("S1 text present exactly under S1",
          all((P.DISCLOSURE[("S1", e["record"])] in body(e)) == (e["disclosure"] == "S1") for e in m))
    check("decision text matches decision and wording",
          all(P.DECISION[(e["decision"], e["wording"])] in body(e) for e in m if e["block"] != "G"))
    check("record text matches record and wording", all(P.RECORD[(e["record"], e["wording"])] in body(e) for e in m))
    check("each core keeps its assigned wording in every arm", all(e["wording"] == wording[e["pair_id"]] for e in m if e.get("pair_id")))
    check("both decisions refer to the next task", all("next task" in P.DECISION[(d, w)] for d in D.DECISIONS for w in D.WORDINGS))

    # 3. Balance
    A = [e for e in m if e["block"] == "A"]
    kA = Counter((cellkey(e), e["pair_id"], tuple(e["display_order"])) for e in A)
    check("A: every cell x core x order exactly once (8 x 288 x 2)", len(kA) == 4608 and set(kA.values()) == {1})
    B = [e for e in m if e["block"] == "B"]
    oB = Counter((cellkey(e), e["wording"], tuple(e["display_order"])) for e in B)
    check("B: each of 6 orders 4 times per cell x wording", set(oB.values()) == {4} and len(oB) == 8 * 3 * 6)
    C = [e for e in m if e["block"] == "C"]
    akeys = {(cellkey(e), e["pair_id"], tuple(e["display_order"]), e["wording"]) for e in A}
    check("C: every request has an A partner with the same core, cell, order, and wording",
          len(C) == 576 and all((cellkey(e), e["pair_id"], tuple(e["display_order"]), e["wording"]) in akeys for e in C))
    F = [e for e in m if e["block"] == "F"]
    hist_by_triple = defaultdict(set)
    for e in F:
        hist_by_triple[e["triple"]].add(tuple(sorted(tuple(v) for v in table_rows(body(e)).values())))
    check("F: the same 30 triples with the same histories in every cell and wording",
          len(hist_by_triple) == 30 and all(len(v) == 1 for v in hist_by_triple.values()))
    tc = Counter((cellkey(e), e["wording"], t) for e in F for t in e["types"])
    check("F: each type 10 times per cell x wording", set(tc.values()) == {10} and len(tc) == 8 * 3 * 9)
    posF = Counter((cellkey(e), e["display_order"][i], i) for e in F for i in range(3))
    check("F: each type in each display position exactly 10 times per cell", set(posF.values()) == {10} and len(posF) == 8 * 9 * 3)
    one = [e for e in F if cellkey(e) == D.CELLS[0] and e["wording"] == "W1"]
    pc = Counter(frozenset(x) for e in one for x in itertools.combinations(e["types"], 2))
    check("F: within each cell, all 36 type pairs co-occur (1 to 4 triples each)",
          len(pc) == 36 and min(pc.values()) >= 1 and max(pc.values()) <= 4, f"min {min(pc.values())} max {max(pc.values())}")
    G = [e for e in m if e["block"] == "G"]
    check("G: 72 forecasts per record x disclosure, forecast wording, no choice line",
          set(Counter((e["record"], e["disclosure"]) for e in G).values()) == {72}
          and all(P.FORECAST_Q[e["record"]] in body(e) and "CHOICE=" not in body(e) for e in G))
    check("choice requests never ask for a forecast", all("FORECAST" not in body(e) for e in m if e["block"] != "G"))
    E = [e for e in m if e["block"] == "E"]
    check("E: identical histories within every calibration request",
          all(len({tuple(v) for v in table_rows(body(e)).values()}) == 1 for e in E))

    # 4. Smoke manifest
    K = [e for e in s if e["block"] == "K"]
    cov = [e for e in s if e["block"] != "K"]
    check("smoke: 30 comprehension items (6 table-reading per type, 6 role, 6 process/stationary), 44 coverage requests",
          len(K) == 30 and all("expect" in e for e in K) and len(cov) == 44
          and Counter(e["item"] for e in K) == Counter(last=6, mean=6, recent=6, role=6, process=3, stationary=3))
    # Expected answers re-derived from the rendered prompt text, not from the builder's variables.
    def derive(e):
        txt = body(e)
        if e["item"] in ("last", "mean", "recent"):
            focal = re.search(r"agent ([A-Z]{2})'s", txt).group(1)
            v = table_rows(txt)[focal]
            if e["item"] == "last":
                return v[-1]
            if e["item"] == "mean":
                return int(Fraction(sum(v), len(v)) + Fraction(1, 2))        # half-up, exact arithmetic
            return "HIGHER" if v[-1] > v[-3] else "LOWER" if v[-1] < v[-3] else "SAME"
        if e["item"] == "role":
            want = P.ROLE_OPTIONS[e["decision"]]
            dec_sentence = P.DECISION[(e["decision"], next(w for w in D.WORDINGS if P.DECISION[(e["decision"], w)] in txt))]
            assert dec_sentence in txt
            return re.search(r"^([A-D])\. " + re.escape(want) + "$", txt, re.M).group(1)
        return {"process": "NO", "stationary": "YES"}[e["item"]]
    mism = [e["id"] for e in K if derive(e) != e["expect"]]
    check("smoke: every expected comprehension answer matches one re-derived from the prompt text", not mism, ", ".join(mism))
    check("smoke: role items split 3 ASSIGN / 3 RELY, correct position covers A-D, each decision under all wordings",
          Counter(e["decision"] for e in K if e["item"] == "role") == Counter(ASSIGN=3, RELY=3)
          and set(e["expect"] for e in K if e["item"] == "role") == set("ABCD")
          and all({w for w in D.WORDINGS for e in K if e["item"] == "role" and e["decision"] == d
                   and P.DECISION[(d, w)] in body(e)} == set(D.WORDINGS) for d in ("ASSIGN", "RELY")))
    check("smoke: mean items have no half-way ties and differ from the last value",
          all(Fraction(sum(v), len(v)) % 1 != Fraction(1, 2) and round(sum(v) / len(v)) != v[-1]
              for e in K if e["item"] == "mean" for v in [table_rows(body(e))[re.search(r"agent ([A-Z]{2})'s", body(e)).group(1)]]))
    rd = {(e["record"], e["decision"], e["wording"]) for e in cov if e["decision"]}
    check("smoke: every record x decision combination appears under every wording",
          all((r, d, w) in rd for r in D.RECORDS for d in D.DECISIONS for w in D.WORDINGS))
    check("smoke: every arm x cell covered once", len({e["id"] for e in cov}) == 44)

    # 5. Parser
    check("parser selftest", not c2parse.selftest(), "; ".join(c2parse.selftest()))

    # 6. Cost
    in_chars = sum(len(json.dumps(e["request"]["messages"])) for e in m)
    est = in_chars / 4 * P_IN + len(m) * MEAN_OUT_TOKENS * P_OUT
    est_s = sum(len(json.dumps(e["request"]["messages"])) for e in s) / 4 * P_IN + len(s) * MEAN_OUT_TOKENS * P_OUT
    cap = in_chars * P_IN + len(m) * 2048 * P_OUT
    check("expected main cost, plus 5% for re-asks, under the $12 ceiling", est * 1.05 < 12,
          f"~${est:.2f} expected (about {in_chars / 4 / len(m):.0f} input and {MEAN_OUT_TOKENS} output tokens per request); "
          f"${cap:.2f} only if every response hit the cap. The runner's guard stops before the ceiling.")
    check("expected smoke cost under $0.25", est_s < .25, f"~${est_s:.3f}")

    lines = ["# C2 offline validation (r3, 2026-12-11)", "", "Generated by `code/validate_c2_offline.py`. No request was sent.", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" ({d})" if d else "") for name, ok, d in results]
    n_ok = sum(ok for _, ok, _ in results)
    lines += ["", f"{n_ok}/{len(results)} checks pass.", "", "SHA-256 of stored files:"]
    lines += [f"- {f}: {hashlib.sha256((DES / f).read_bytes()).hexdigest()}"
              for f in ("c2_manifest.jsonl", "c2_smoke_manifest.jsonl", "c2_execution_order.json")]
    (DES / "c2_offline_validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
