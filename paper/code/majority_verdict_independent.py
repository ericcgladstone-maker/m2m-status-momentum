"""Independent recomputation of the post hoc majority-verdict analysis, written separately from
majority_verdict.py and the main analysis code, from the raw provider responses and the manifest.
Writes si/majority_verdict_independent_output.txt and si/majority_verdict_independent.csv
(read by check_figures.py and check_numbers.py)."""
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTD = Path(__file__).resolve().parents[1] / "si"
PANEL8 = ["qwen25_7b","luna_none","luna_medium","sol62_medium","astra62_medium","haiku55_off","sonnet55_off","gemini38flash"]
out = []
ROWS = []
def P(*a): out.append(" ".join(str(x) for x in a))

man = [json.loads(l) for l in open(ROOT / "design" / "c2x_manifest.jsonl")]
byid = {x["id"]: x for x in man}

def table(x):
    rows = {}
    txt = x["request"]["messages"][-1]["content"]
    for line in txt.split("\n"):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 12 and parts[0] in x["candidates"]:
            rows[parts[0]] = [int(v) for v in parts[1:]]
    assert set(rows) == set(x["candidates"]), x["id"]
    # table row order must equal candidates order
    order = [l.split("|")[0].strip() for l in txt.split("\n") if l.split("|")[0].strip() in x["candidates"]]
    assert order == x["candidates"], (x["id"], order)
    return rows

CH = re.compile(r"CHOICE\s*=\s*([A-Za-z]+)")
def my_parse(text, cands):
    """Independent parse: last non-empty line must be CHOICE=<label> (allow md emphasis); else
    fall back to last CHOICE= occurrence anywhere (lenient)."""
    t = (text or "").strip()
    if not t: return None, None
    last = t.split("\n")[-1].strip().strip("*` ")
    m = re.fullmatch(r"CHOICE\s*=\s*([A-Za-z]+)\.?", last)
    strict = m.group(1) if m and m.group(1) in cands else None
    allm = CH.findall(t)
    lenient = allm[-1] if allm and allm[-1] in cands else None
    return strict, lenient

def load_cfg(files, idmap):
    """Return id -> final response record (last ok retry if any, else last attempt)."""
    recs = collections.defaultdict(list)
    for f in files:
        for l in open(f):
            d = json.loads(l)
            if d.get("kind") == "response": recs[d["id"]].append(d)
    res = {}
    for mid, sid in idmap.items():
        rs = sorted(recs.get(sid, []), key=lambda r: (r.get("retry", 0), r.get("t", 0)))
        oks = [r for r in rs if r.get("status") == "ok"]
        res[mid] = (oks[-1] if oks else (rs[-1] if rs else None), len(rs))
    return res

configs = {}
for c in PANEL8:
    configs[c] = load_cfg([ROOT / "data" / "c2x_main" / c / "responses.jsonl"], {x["id"]: x["id"] for x in man})
# gpt41mini: original runs (c2 / c2f) via source_id
g = {}
g.update(load_cfg(sorted((ROOT / "data" / "c2").glob("responses_shard*.jsonl")), {x["id"]: x["source_id"] for x in man if x["source_study"]=="c2"}))
g.update(load_cfg([ROOT / "data" / "c2f" / "responses.jsonl"], {x["id"]: x["source_id"] for x in man if x["source_study"]=="c2f"}))
configs["gpt41mini"] = g

# relevant ids
qn = [x for x in man if x["component"]=="Q" and x.get("cue_cell")=="N"]
ma = [x for x in man if x["component"]=="MA"]
rel_ids = [x["id"] for x in qn+ma]

def choice(cfg, mid):
    r, n = configs[cfg][mid]
    x = byid[mid]
    if r is None: return None, "missing"
    strict, lenient = my_parse(r.get("text"), x["candidates"])
    pv = r.get("value") if r.get("status")=="ok" else None
    return pv, (strict, lenient, r.get("status"), n, r.get("returned_model"))

# ---- parse audit over relevant ids
P("=== Parse audit (Q-N and MA requests) ===")
for cfg in PANEL8+["gpt41mini"]:
    agree = dis = miss = 0; models = collections.Counter(); notes = []
    for mid in rel_ids:
        pv, info = choice(cfg, mid)
        if info == "missing": miss += 1; notes.append(f"MISSING {mid}"); continue
        strict, lenient, st, n, rm = info
        models[rm] += 1
        if pv is None: notes.append(f"NO PARSED VALUE {mid} status={st} strict={strict} lenient={lenient}")
        if pv is not None and pv not in byid[mid]["candidates"]: notes.append(f"VALUE NOT CANDIDATE {mid} {pv}")
        if pv == strict: agree += 1
        else:
            dis += 1; notes.append(f"parsed={pv} my_strict={strict} my_lenient={lenient} {mid}")
        if n > 1: notes.append(f"retries n={n} {mid} final status={st}")
    P(f"{cfg}: parsed==my_strict {agree}, differ {dis}, missing {miss}, returned_models {dict(models)}")
    for s in notes: P("   ", s)

def get(cfg, mid):
    pv, info = choice(cfg, mid)
    return pv

def verdict(mid, panel):
    x = byid[mid]; cnt = collections.Counter()
    nmiss = 0
    for c in panel:
        v = get(c, mid)
        if v is None: nmiss += 1
        else: cnt[v] += 1
    a, b = x["candidates"]
    n = len(panel); half = n/2
    if cnt[a] > half: v = a
    elif cnt[b] > half: v = b
    elif cnt[a] == cnt[b] == half: v = "TIE"
    else: v = "INDET"  # only possible with missing responses
    return v, cnt[a], cnt[b], nmiss

def classify(v1, x1, v2, x2):
    t1, t2 = v1=="TIE", v2=="TIE"
    if t1 and t2: return "tie_both"
    if t1 or t2: return "tie_one"
    r1 = x1["roles"][v1]; r2 = x2["roles"][v2]
    if r1 == r2: return "kept"
    pos1 = x1["candidates"].index(v1); pos2 = x2["candidates"].index(v2)
    if pos1 == 0 and pos2 == 0: return "reversed_first"
    if pos1 == 1 and pos2 == 1: return "reversed_second"
    return "??"

CLASSES = ["kept","reversed_first","reversed_second","tie_one","tie_both"]

def group(entries):
    gp = collections.OrderedDict()
    for x in entries: gp.setdefault((x["record"], x["pair_id"]), []).append(x)
    for k, v in gp.items():
        assert len(v)==2 and v[0]["display_order"][0]!=v[1]["display_order"][0], (k, [e["display_order"] for e in v])
    return gp

# ---- Set 1: near-identical
P("\n=== Set 1 checks: Y = higher block-10 value ===")
qg = group(qn)
P("comparisons:", len(qg), "pair_ids:", len({k[1] for k in qg}))
mism = 0
for k, v in qg.items():
    for x in v:
        rows = table(x); a, b = x["candidates"]
        hi = a if rows[a][9] > rows[b][9] else (b if rows[b][9] > rows[a][9] else None)
        ylab = [l for l, r in x["roles"].items() if r=="Y"][0]
        if hi != ylab: mism += 1; P("MISMATCH", x["id"], rows, x["roles"])
    # also both orders same histories?
    r0 = table(v[0]); r1 = table(v[1])
    h0 = {v[0]["roles"][l]: r0[l] for l in r0}; h1 = {v[1]["roles"][l]: r1[l] for l in r1}
    if h0 != h1: P("NOTE histories differ across orders", k)
P("Y mismatches:", mism)

# ---- Set 2: strongly differentiated
from fractions import Fraction as F
def slope(vals):
    n = len(vals); xs = range(n); mx = F(n-1, 2); my = F(sum(vals), n)
    return sum((i-mx)*(v-my) for i, v in zip(xs, vals)) / sum((i-mx)**2 for i in xs)
P("\n=== Set 2 selection ===")
mag = collections.OrderedDict()
for x in ma:
    k = (x["record"], x["pair_id"])
    rows = table(x); rr = {x["roles"][l]: rows[l] for l in rows}
    assert set(rr)=={"D","U"}, x["id"]
    s = abs(slope(rr["D"]) - slope(rr["U"]))
    if k in mag: assert abs(mag[k]-s) < 1e-9, k
    else: mag[k] = s
selected = []
for rec in ["PERF","REP"]:
    keys = [k for k in mag if k[0]==rec]
    P(rec, "pair_ids:", len(keys))
    ranked = sorted(keys, key=lambda k: -mag[k])  # stable sort = manifest first appearance on ties
    top = ranked[:len(keys)//3]
    cut = mag[top[-1]]; nxt = mag[ranked[len(top)]]
    P(f"  kept {len(top)}; cutoff |dslope|={float(cut):.6f}, next={float(nxt):.6f}" + ("  (TIE AT BOUNDARY)" if abs(cut-nxt)==0 else ""))
    tiegrp = [k for k in ranked if mag[k] == cut]
    P(f"  pair_ids at cutoff value {float(cut):.6f}: {[k[1] for k in tiegrp]}; admitted by first-appearance tie-break: {[k[1] for k in tiegrp if k in top]}")
    P("  selected:", ", ".join(f"{k[1]}({float(mag[k]):.4f})" for k in top))
    selected += top
mg = group(ma)
sg = collections.OrderedDict((k, mg[k]) for k in selected)

def report(name, gp, panel, nearid):
    P(f"\n--- {name} | panel of {len(panel)} (omitting {[c for c in PANEL8+['gpt41mini'] if c not in panel]}) ---")
    cls = collections.Counter(); xt = collections.Counter(); unan = collections.Counter(); indet = []
    for k, v in gp.items():
        res = {}
        for x in v:
            vv, ca, cb, nm = verdict(x["id"], panel)
            if nm or vv=="INDET": indet.append((x["id"], vv, ca, cb, nm))
            res[x["id"]] = (x, vv, ca, cb)
        (x1, v1, a1, b1), (x2, v2, a2, b2) = res.values()
        c = classify(v1, x1, v2, x2); cls[c] += 1
        ny = {x["display_order"][0]: (a if x["roles"][x["candidates"][0]] == "Y" else b) for x, vv, a, b in res.values()} if nearid else {}
        ROWS.append(dict(set=name.split(" (")[0], n_systems=len(panel), omitted="+".join(c for c in PANEL8+["gpt41mini"] if c not in panel) or "none", record=k[0], pair=k[1], cls=c,
                         nY_Yfirst=ny.get("Y", ""), nY_Ysecond=ny.get("X", "")))
        line = f"  {k[0]} {k[1]}: " + " | ".join(f"order {x['display_order']} first={x['candidates'][0]}:{a} second={x['candidates'][1]}:{b} -> {vv if vv=='TIE' else x['roles'][vv]}" for x, vv, a, b in res.values()) + f"  => {c}"
        P(line)
        if nearid:
            for x, vv, a, b in res.values():
                role = "tie" if vv=="TIE" else x["roles"][vv]
                if x["display_order"][0]=="Y": yf = role
                else: ys = role
                if max(a, b) == len(panel): unan["Y first" if x["display_order"][0]=="Y" else "Y second"] += 1
            xt[(yf, ys)] += 1
    P(f"  N comparisons = {len(gp)}")
    P("  classes:", {c: cls[c] for c in CLASSES}, "other:", {c: n for c, n in cls.items() if c not in CLASSES})
    if indet: P("  verdicts affected by missing responses:", indet)
    if nearid:
        P("  crosstab rows = verdict when Y listed first, cols = verdict when Y listed second")
        P("              X    Y  tie")
        for r in ["X","Y","tie"]:
            P(f"    {r:>4}  " + " ".join(f"{xt[(r,c)]:>4}" for c in ["X","Y","tie"]))
        P(f"  unanimous ({len(panel)}/{len(panel)} same candidate): Y-listed-first order {unan['Y first']}, Y-listed-second order {unan['Y second']}")

P("\n=== Raw-text spot check (first 2 Q-N ids per config) ===")
for cfg in PANEL8+["gpt41mini"]:
    for mid in [qn[0]["id"], qn[1]["id"]]:
        r,_ = configs[cfg][mid]
        P(f"  {cfg} {mid} parsed={r.get('value')} cands={byid[mid]['candidates']} tail={(r.get('text') or '')[-60:]!r}")
P("\n=== RESULTS ===")
for panel in [PANEL8, [c for c in PANEL8 if c != "luna_none"], [c for c in PANEL8 if c != "luna_medium"], PANEL8+["gpt41mini"]]:
    report("Set 1 near-identical (Q, cue_cell N)", qg, panel, True)
    report("Set 2 strongly differentiated (MA top third)", sg, panel, False)

P("\n=== Sensitivity: boundary-tied pair excluded by tie-break (h204) ===")
for panel in [PANEL8, PANEL8+["gpt41mini"]]:
    report("h204 only", collections.OrderedDict((k, mg[k]) for k in [("PERF","h204"),("REP","h204")]), panel, False)
OUTD.mkdir(exist_ok=True)
(OUTD / "majority_verdict_independent_output.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
import csv
with (OUTD / "majority_verdict_independent.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ROWS[0])); w.writeheader(); w.writerows(r for r in ROWS if not r["set"].startswith("h204"))
print("\n".join(out))
