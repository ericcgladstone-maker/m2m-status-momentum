#!/usr/bin/env python3
"""Independent verification of the C2X cross-model replication.

Written from the verification brief only. Does not read or import any c2x_* or
c2_joint* production code. Uses only manifest fields id, component, record,
cue_cell, offset, pair_id, candidates, request.messages[1].content, and the raw
provider bodies in the response logs. Roles are derived from the pipe table.

Usage:  python3 verify_independent.py            (rerunnable; overwrites results.csv)
Outputs: results.csv (config, record, stat, value) and anomalies.txt next to this file.
"""
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MANIFEST = os.path.join(ROOT, "design", "c2x_manifest.jsonl")
DATA_DIRS = [os.path.join(ROOT, "data", "c2x_main"),
             os.path.expanduser("~/.local/m2m-status-momentum/c2x_main")]
CONFIGS = ["sonnet55_off", "haiku55_off", "luna_none", "luna_medium",
           "sol62_medium", "astra62_medium", "gemini38flash", "qwen25_7b"]
PROVIDER = {"sonnet55_off": "anthropic", "haiku55_off": "anthropic",
            "luna_none": "openai", "luna_medium": "openai", "sol62_medium": "openai",
            "astra62_medium": "openai", "gemini38flash": "gemini", "qwen25_7b": "ollama"}
N_EXPECTED = 1008

CHOICE_LINE = re.compile(r"^\s*\**\s*CHOICE\s*=\s*(.*?)\s*\**\s*$", re.IGNORECASE)
CHOICE_ANY = re.compile(r"CHOICE\s*=", re.IGNORECASE)

anomalies = []


def note(msg):
    anomalies.append(msg)


# ---------------------------------------------------------------- manifest
def parse_table(prompt):
    rows = {}
    order = []
    header_seen = False
    for line in prompt.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 12:
            continue
        if cells[0] == "Agent":
            header_seen = True
            assert cells[1:] == [f"Block {i}" for i in range(1, 12)], line
            continue
        if header_seen:
            vals = [float(x) for x in cells[1:12]]
            rows[cells[0]] = vals
            order.append(cells[0])
    return order, rows


def last_argmax(v):
    m = max(v)
    return max(i for i, x in enumerate(v) if x == m)


def derive(entry):
    """Return dict with r1 (label or None), first label, and flags."""
    comp = entry["component"]
    cands = entry["candidates"]
    prompt = entry["request"]["messages"][1]["content"]
    order, rows = parse_table(prompt)
    out = {"prompt": prompt, "first": cands[0], "r1": None, "rowvals": None}
    if len(order) != 2 or sorted(order) != sorted(cands):
        note(f"TABLE {entry['id']}: rows {order} vs candidates {cands}")
        return out
    if order[0] != cands[0]:
        note(f"ORDER {entry['id']}: table first row {order[0]} != candidates[0] {cands[0]}")
    a, b = cands
    va, vb = rows[a], rows[b]
    out["rowvals"] = (tuple(va), tuple(vb))
    if comp in ("MA", "R") or (comp == "RP" and False):
        if abs(sum(va) - sum(vb)) > 1e-9:
            note(f"MEAN {entry['id']}: means differ {sum(va)/11:.3f} vs {sum(vb)/11:.3f}")
        ia, ib = last_argmax(va), last_argmax(vb)
        # primary rule: the block at which the largest value occurs; with ties
        # within a row, the last block at which it attains its own maximum.
        if ia > ib:
            out["r1"] = a
        elif ib > ia:
            out["r1"] = b
        else:
            note(f"AMBIG {entry['id']}: both rows peak last at block {ia+1}")
        # report whether first-occurrence rule agrees with last-occurrence rule
        fa, fb = va.index(max(va)), vb.index(max(vb))
        if (fa > fb) != (ia > ib) or fa == fb:
            note(f"TIEINFO {entry['id']}: first-occurrence argmax ({fa+1},{fb+1}) "
                 f"vs last-occurrence ({ia+1},{ib+1}); rule used last-occurrence")
    elif comp == "Q":
        if va[10] != vb[10]:
            note(f"QFINAL {entry['id']}: final values differ {va[10]} vs {vb[10]}")
        da, db = va[10] - va[9], vb[10] - vb[9]
        if da > 0 and db < 0:
            out["r1"] = a
        elif db > 0 and da < 0:
            out["r1"] = b
        else:
            note(f"AMBIG {entry['id']}: final moves {da} and {db}")
    elif comp == "E":
        if va != vb:
            note(f"EDIFF {entry['id']}: E rows not identical")
    return out


def load_manifest():
    M = {}
    with open(MANIFEST) as f:
        for line in f:
            e = json.loads(line)
            d = derive(e)
            M[e["id"]] = {
                "id": e["id"], "component": e["component"], "record": e["record"],
                "cue_cell": e.get("cue_cell"), "offset": e.get("offset"),
                "pair_id": e["pair_id"], "candidates": e["candidates"], **d}
    # RP -> original by identical prompt text
    by_prompt = defaultdict(list)
    for k, e in M.items():
        if e["component"] != "RP":
            by_prompt[e["prompt"]].append(k)
    for k, e in M.items():
        if e["component"] == "RP":
            orig = by_prompt.get(e["prompt"], [])
            if len(orig) != 1:
                note(f"RPMATCH {k}: {len(orig)} originals with identical prompt")
            e["orig"] = orig[0] if len(orig) == 1 else None
    # history structure check
    H = defaultdict(list)
    for k, e in M.items():
        if e["component"] != "RP":
            H[(e["component"], e["record"], e["pair_id"])].append(k)
    for h, ks in H.items():
        if h[0] == "E":
            if len(ks) != 1:
                note(f"HIST {h}: E pair_id has {len(ks)} requests (expected 1, single order)")
            continue
        if len(ks) != 2:
            note(f"HIST {h}: {len(ks)} requests")
        else:
            # labels are fresh per request, so compare the number rows
            e0, e1 = M[ks[0]], M[ks[1]]
            if e0["rowvals"] is None or e0["rowvals"] != e1["rowvals"][::-1]:
                note(f"HIST {h}: rows not display-swapped between the two requests")
            elif e0["r1"] and e1["r1"]:
                r0 = e0["rowvals"][e0["candidates"].index(e0["r1"])]
                r1 = e1["rowvals"][e1["candidates"].index(e1["r1"])]
                if r0 != r1:
                    note(f"HIST {h}: derived r1 is a different row in the two orders")
    return M, H


# ---------------------------------------------------------------- responses
def answer_text(provider, raw):
    body = json.loads(raw) if isinstance(raw, str) else raw
    meta = {}
    if provider == "anthropic":
        parts = [b.get("text", "") for b in body.get("content") or [] if b.get("type") == "text"]
        meta["finish"] = body.get("stop_reason")
        meta["thinking_blocks"] = sum(1 for b in body.get("content") or [] if b.get("type") in ("thinking", "redacted_thinking"))
        return "".join(parts), meta
    if provider == "openai":
        ch = body["choices"][0]
        meta["finish"] = ch.get("finish_reason")
        meta["refusal"] = ch["message"].get("refusal")
        return ch["message"].get("content") or "", meta
    if provider == "gemini":
        c = body["candidates"][0]
        meta["finish"] = c.get("finishReason")
        parts = (c.get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), meta
    if provider == "ollama":
        meta["finish"] = body.get("done_reason")
        return (body.get("message") or {}).get("content") or "", meta
    raise ValueError(provider)


def parse_choice(text, cands):
    vals = []
    for line in text.splitlines():
        m = CHOICE_LINE.match(line)
        if m:
            v = m.group(1).strip().upper()
            if v.endswith("."):
                v = v[:-1]
            vals.append(v)
    info = {"n_lines": len(vals),
            "n_any": len(CHOICE_ANY.findall(text))}
    lines = [l for l in text.splitlines() if l.strip()]
    info["last_line_is_choice"] = bool(lines) and bool(CHOICE_LINE.match(lines[-1]))
    if not vals:
        return None, "no_choice_line", info
    if len(set(vals)) > 1:
        return None, "multiple_distinct", info
    if vals[0] not in cands:
        return None, f"not_candidate:{vals[0]}", info
    return vals[0], "ok", info


def find_log(cfg):
    for d in DATA_DIRS:
        p = os.path.join(d, cfg, "responses.jsonl")
        if os.path.exists(p):
            return p
    return None


def load_config(cfg, M):
    path = find_log(cfg)
    if not path:
        return None, None
    best = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                note(f"{cfg}: unparseable log line (possibly partial write)")
                continue
            if r.get("kind") != "response":
                continue
            rid = r["id"]
            rt = int(r.get("retry", 0))
            if rid not in best or rt >= best[rid][0]:
                best[rid] = (rt, r)
    choices = {}
    for rid, (rt, r) in best.items():
        if rid not in M:
            note(f"{cfg}: id not in manifest {rid}")
            continue
        raw = r.get("raw")
        if raw in (None, "", "None"):
            choices[rid] = (None, "no_raw", {})
            continue
        try:
            text, meta = answer_text(PROVIDER[cfg], raw)
        except Exception as ex:  # noqa
            choices[rid] = (None, f"raw_unreadable:{type(ex).__name__}", {})
            continue
        v, status, info = parse_choice(text, M[rid]["candidates"])
        info.update(meta)
        info["text_tail"] = text[-160:].replace("\n", " / ")
        choices[rid] = (v, status, info)
        fin = str(meta.get("finish"))
        if fin.lower() not in ("stop", "end_turn", "none"):
            note(f"{cfg} FINISH {rid}: finish={fin} status={status}")
        if meta.get("refusal"):
            note(f"{cfg} REFUSAL {rid}: {meta['refusal']!r}")
        if status != "ok":
            note(f"{cfg} INVALID {rid}: {status} | tail: {info['text_tail']!r}")
        elif info["n_lines"] > 1:
            note(f"{cfg} REPEATED_CHOICE {rid}: {info['n_lines']} identical CHOICE lines")
        if status == "ok" and not info["last_line_is_choice"]:
            note(f"{cfg} CHOICE_NOT_LAST {rid}: tail {info['text_tail']!r}")
        if info["n_any"] > info["n_lines"]:
            note(f"{cfg} CHOICE_INLINE {rid}: {info['n_any']} 'CHOICE=' occurrences, "
                 f"{info['n_lines']} full CHOICE lines")
    return choices, path


# ---------------------------------------------------------------- stats
def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def compute(cfg, M, H, ch, rows):
    def put(rec, stat, val):
        rows.append({"config": cfg, "record": rec, "stat": stat, "value": val})

    put("ALL", "n_ids_logged", len(ch))
    put("ALL", "complete", int(len(ch) >= N_EXPECTED))
    inv = Counter()
    for rid, (v, s, _) in ch.items():
        if v is None:
            inv[M[rid]["component"]] += 1
    for comp in ("MA", "Q", "R", "E", "RP"):
        put("ALL", f"invalid_{comp}", inv[comp])
        put("ALL", f"n_logged_{comp}", sum(1 for r in ch if M[r]["component"] == comp))
    put("ALL", "invalid_total", sum(inv.values()))

    def val(rid):
        return ch[rid][0] if rid in ch else None

    for rec in ("PERF", "REP", "ALL"):
        def sel(comp, **kw):
            out = []
            for k, e in M.items():
                if e["component"] != comp or (rec != "ALL" and e["record"] != rec):
                    continue
                if any(e.get(a) != b for a, b in kw.items()):
                    continue
                if val(k) is not None:
                    out.append(k)
            return out

        # 1 MA
        ks = [k for k in sel("MA") if M[k]["r1"]]
        put(rec, "MA_P_r1", mean([val(k) == M[k]["r1"] for k in ks]))
        put(rec, "MA_n", len(ks))
        # 2 Q
        pq = {}
        for cell in ("AY", "AX", "T", "W", "N"):
            ks = [k for k in sel("Q", cue_cell=cell) if M[k]["r1"]]
            pq[cell] = mean([val(k) == M[k]["r1"] for k in ks])
            put(rec, f"Q_P_X_{cell}", pq[cell])
            put(rec, f"Q_n_{cell}", len(ks))
        put(rec, "Q_AX_minus_AY", pq["AX"] - pq["AY"])
        # 3 R
        P = {}
        for off in (0, 1, 2, 3):
            ks = [k for k in sel("R", offset=off) if M[k]["r1"]]
            P[off] = mean([val(k) == M[k]["r1"] for k in ks])
            put(rec, f"R_P_r1_k{off}", P[off])
            put(rec, f"R_n_k{off}", len(ks))
        put(rec, "R_step_S", (P[1] - P[2]) - ((P[0] - P[1]) + (P[2] - P[3])) / 2)
        # 4 E
        ks = sel("E")
        put(rec, "E_P_first", mean([val(k) == M[k]["first"] for k in ks]))
        put(rec, "E_n", len(ks))
        # 5 N: first-listed chosen in both orders
        both, nh = 0, 0
        for (comp, r, pid), hk in H.items():
            if comp != "Q" or (rec != "ALL" and r != rec) or len(hk) != 2:
                continue
            if M[hk[0]]["cue_cell"] != "N":
                continue
            if all(val(k) is not None for k in hk):
                nh += 1
                both += all(val(k) == M[k]["first"] for k in hk)
        put(rec, "N_share_first_both_orders", both / nh if nh else float("nan"))
        put(rec, "N_histories", nh)
        # 6 MA position effect
        diffs = []
        for (comp, r, pid), hk in H.items():
            if comp != "MA" or (rec != "ALL" and r != rec) or len(hk) != 2:
                continue
            if not all(val(k) is not None and M[k]["r1"] for k in hk):
                continue
            first = [k for k in hk if M[k]["first"] == M[k]["r1"]]
            second = [k for k in hk if M[k]["first"] != M[k]["r1"]]
            if len(first) != 1 or len(second) != 1:
                note(f"MAPOS {pid}: r1 not listed first in exactly one order")
                continue
            diffs.append(int(val(first[0]) == M[first[0]]["r1"]) -
                         int(val(second[0]) == M[second[0]]["r1"]))
        put(rec, "MA_position_effect", mean(diffs))
        put(rec, "MA_position_histories", len(diffs))
        # 8 RP stability
        same = []
        for k, e in M.items():
            if e["component"] != "RP" or (rec != "ALL" and e["record"] != rec):
                continue
            o = e.get("orig")
            if o and val(k) is not None and val(o) is not None:
                same.append(val(k) == val(o))
        put(rec, "RP_share_same", mean(same))
        put(rec, "RP_n_pairs", len(same))


def main():
    M, H = load_manifest()
    rows = []
    status = []
    for cfg in CONFIGS:
        ch, path = load_config(cfg, M)
        if ch is None:
            status.append(f"{cfg}: no log found")
            continue
        status.append(f"{cfg}: {len(ch)} ids ({'complete' if len(ch) >= N_EXPECTED else 'INCOMPLETE'}) from {path}")
        compute(cfg, M, H, ch, rows)
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "record", "stat", "value"])
        w.writeheader()
        for r in rows:
            v = r["value"]
            if isinstance(v, float):
                r["value"] = "" if v != v else f"{v:.6f}"
            w.writerow(r)
    with open(os.path.join(HERE, "anomalies.txt"), "w") as f:
        f.write("\n".join(status) + "\n\n" + "\n".join(anomalies) + "\n")
    print("\n".join(status))
    kinds = Counter(a.split(":")[0].split(" ")[0] if not a.split(" ")[0] in CONFIGS
                    else " ".join(a.split(" ")[:2]).rstrip(":") for a in anomalies)
    print("\nAnomaly counts:")
    for k, n in sorted(kinds.items()):
        print(f"  {k}: {n}")


if __name__ == "__main__":
    main()
