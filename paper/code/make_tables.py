"""Build the SI tables (Markdown) directly from the verified analysis outputs.

Every value is read from analysis/c2x/*.csv or analysis/c2/main.csv and formatted with
common.r2 (two decimals, half away from zero). Output: si/tables/<name>.md, one file per
table, inserted into si.md by build_docs.py at [[TABLE:<name>]] markers.
"""
import pandas as pd
import common as C

OUT = C.DRAFT / "si" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
X = C.C2X
EST = pd.read_csv(X / "estimates.csv")
REC = pd.read_csv(X / "reconcile_estimates.csv")
RCON = pd.read_csv(X / "reconcile_contrasts.csv")
r2 = C.r2


def get(df, cfg, stat, col="config"):
    row = df[(df[col] == cfg) & (df["stat"] == stat)]
    if row.empty:
        return None
    return row.iloc[0]


def ci(row):
    if row is None:
        return "–"
    return f"{r2(row['est'])} ({r2(row['lo'])}, {r2(row['hi'])})"


def pt(row):
    return "–" if row is None else r2(row["est"])


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def write(name, text):
    (OUT / f"{name}.md").write_text(text)


# S1. Systems, tokens, cost, missing responses
tok = pd.read_csv(X / "tokens_and_cost.csv").set_index("config")
stat = pd.read_csv(X / "status_by_component.csv").fillna(0)
SETTING = {
    "gpt41mini": ("OpenAI", "temperature 0 (exploratory experiments)", "2,048"),
    "qwen25_7b": ("Qwen (open weight, local)", "temperature 0, seed 0", "2,048"),
    "luna_none": ("OpenAI", "reasoning effort none", "2,048"),
    "luna_medium": ("OpenAI", "reasoning effort medium", "16,000"),
    "sol62_medium": ("OpenAI", "reasoning effort medium", "16,000"),
    "astra62_medium": ("OpenAI", "reasoning effort medium", "16,000"),
    "haiku55_off": ("Anthropic", "thinking off", "2,048"),
    "sonnet55_off": ("Anthropic", "thinking off", "2,048"),
    "gemini38flash": ("Google", "thinking level medium", "16,000"),
}
# Maximum output tokens (reasoning included) and finish status, over every attempt including retries,
# read directly from the archived provider responses.
import json as _json
RAW = {}
for c in C.CONFIGS:
    f = C.PROJ / "data" / "c2x_main" / c / "responses.jsonl"
    if not f.exists():
        continue
    mx, n, ok = 0, 0, 0
    for line in open(f):
        rec = _json.loads(line)
        if rec.get("kind") != "response":
            continue
        n += 1
        mx = max(mx, (rec.get("usage") or {}).get("out") or 0)
        ok += str(rec.get("finish_reason")).lower() in ("stop", "end_turn")
    RAW[c] = (mx, ok, n)
rows = []
for c in C.CONFIGS:
    fam, setting, cap = SETTING[c]
    if c in tok.index:
        t = tok.loc[c]
        s = stat[stat.config == c]
        miss = int(s["no_choice"].sum() + s["ineligible"].sum())
        miss = 1008 - int(s["ok"].sum())
        rm = "–" if pd.isna(t["reasoning_mean"]) else f"{t['reasoning_mean']:.0f}"
        mx, ok, n = RAW[c]
        rows.append([C.SHORT[c].split(" (")[0], fam, setting, cap, f"{t['out_mean']:.0f}", f"{mx:,}", rm,
                     f"{ok:,} of {n:,}", miss, f"${t['cost']:.2f}"])
    else:
        rows.append(["gpt-4.1-mini-2025-04-14", fam, setting, cap, "–", "–", "–", "–", "–", "–"])
write("S1_systems", md(["Model", "Family", "Setting", "Output cap", "Mean output tokens", "Maximum output tokens", "Mean reasoning tokens",
                        "Responses finished normally", "Missing final responses", "Cost"], rows))

# S2. Mirror pairs
rows = []
for c in C.CONFIGS:
    rows.append([C.SHORT[c], pt(get(EST, c, "F1 P(D) MA PERF")), pt(get(EST, c, "F1 P(D) MA REP")),
                 ci(get(EST, c, "F1 P(D) MA pooled")), ci(get(EST, c, "F1 trend gradient (t3-t1) pooled")),
                 ci(get(REC, c, "P(D) MA, excl. h144 h146 | pooled"))])
write("S2_mirror", md(["System", "Performance", "Reputation", "Pooled (95% CI)", "Top minus bottom third of slope difference", "Pooled, excluding two near-zero-slope cores"], rows))

# S3. Cue cells: rates
rows = []
for c in C.CONFIGS:
    r = [C.SHORT[c]]
    for cell in ["AY", "AX", "N", "T", "W"]:
        p, q = get(EST, c, f"P(X) {cell} PERF"), get(EST, c, f"P(X) {cell} REP")
        r.append(f"{r2(p['est'])} / {r2(q['est'])}")
    rows.append(r)
write("S3_cue_rates", md(["System", "AY", "AX", "N", "T", "W"], rows))

# S4. Cue contrasts
rows = []
for c in C.CONFIGS:
    rows.append([C.SHORT[c], ci(get(EST, c, "F2 AX-AY pooled")), ci(get(REC, c, "T-W | pooled")),
                 ci(get(REC, c, "T-N | pooled")), ci(get(REC, c, "W-N | pooled"))])
write("S4_cue_contrasts", md(["System", "AX − AY", "T − W", "T − N", "W − N"], rows))

# S5. Position effects
rows = []
for c in C.CONFIGS:
    rows.append([C.SHORT[c], ci(get(REC, c, "PE identical (E) | pooled")), ci(get(REC, c, "PE near-identical (N) | pooled")),
                 ci(get(REC, c, "PE strong trend (MA top tertile) | pooled")), ci(get(REC, c, "PE all MA | pooled")),
                 ci(get(REC, c, "PE N minus PE strong | pooled"))])
write("S5_position", md(["System", "Identical", "Near-identical", "Strong", "All mirror pairs", "Near-identical − Strong"], rows))

# S6. Composition
dec = pd.read_csv(X / "bound_decomposition.csv")
rows = []
for c in C.CONFIGS:
    for g, n in [("N", 24), ("strong", 32)]:
        d = dec[(dec.config == c) & (dec.group == g)]
        if d.empty:
            continue
        d = d.iloc[0]
        cc, fb, sb = round(d.content_consistent * n), round(d.first_both * n), round(d.second_both * n)
        rows.append([C.SHORT[c], "near-identical" if g == "N" else "strong", n, cc, fb, sb,
                     r2(d.PE), r2(1 - d.content_consistent), r2(d.bound_2min)])
write("S6_composition", md(["System", "Comparison type", "Comparisons", "Same record", "First in both", "Second in both", "PE", "1 − same-record share", "2 min{P, 1 − P}"], rows))

# S7. Constant-weight benchmark
bm = pd.read_csv(X / "bound_model_benchmark.csv")
f7 = pd.read_csv(X / "f7_predictions.csv").set_index(["config", "record"])
ovp = pd.read_csv(X / "reconcile_observed_vs_predicted.csv").set_index(["config", "record"])
rows, rowsB = [], []
for _, b in bm[bm.model == "slope"].iterrows():
    deg = "†" if b.config == "astra62_medium" and b.record == "REP" else ""
    pfb = f7.loc[(b.config, b.record), "pred_first_both_N"]
    ofb = ovp.loc[(b.config, b.record), "obs_first_both_N"]
    assert abs(ovp.loc[(b.config, b.record), "pred_first_both_N"] - pfb) < 1e-9
    o = ovp.loc[(b.config, b.record)]
    assert abs(o.obs_first_E - b.obs_first_E) < 1e-9 and abs(o.pred_first_E - b.pred_first_E) < 1e-9
    om = (lambda v: "†") if deg else r2
    rows.append([C.SHORT[b.config] + deg, b.record, om(b.pred_first_E), r2(b.obs_first_E), om(o.E_obs_minus_pred),
                 om(pfb), r2(ofb), om(o.N_obs_minus_pred)])
    rowsB.append([C.SHORT[b.config] + deg, b.record, om(b.gamma), om(b.pred_PE_N), r2(b.obs_PE_N),
                  om(b.pred_PE_strong), r2(b.obs_PE_strong)])
write("S7_benchmark_slope", md(["System", "Record", "Identical Pred.", "Identical Obs.", "Identical Obs. − Pred.", "Near-identical Pred.", "Near-identical Obs.", "Near-identical Obs. − Pred."], rows))
write("S7_benchmark_slope_B", md(["System", "Record", "γ", "N PE Pred.", "N PE Obs.", "Strong PE Pred.", "Strong PE Obs."], rowsB))
rows = []
for _, b in bm[bm.model == "rw"].iterrows():
    deg = b.config == "astra62_medium" and b.record == "REP"
    om = (lambda v: "†") if deg else r2
    rows.append([C.SHORT[b.config] + ("†" if deg else ""), b.record, om(b["lambda"]), om(b.gamma), om(b.pred_first_E), r2(b.obs_first_E),
                 om(b.pred_PE_N), r2(b.obs_PE_N), om(b.pred_PE_strong), r2(b.obs_PE_strong)])
write("S7b_benchmark_rw", md(["System", "Record", "λ", "γ", "Identical Pred.", "Identical Obs.", "Near-identical PE Pred.", "Near-identical PE Obs.", "Strong PE Pred.", "Strong PE Obs."], rows))

# S8. Luna
g = pd.read_csv(X / "bound_luna_gamma.csv")
rows = [[b.record, r2(b.gamma_none), r2(b.gamma_medium), f"{r2(b['diff'])} ({r2(b.lo)}, {r2(b.hi)})", int(b.reps)] for _, b in g.iterrows()]
write("S8_luna_gamma", md(["Record", "γ, reasoning none", "γ, reasoning medium", "Difference (95% CI)", "Bootstrap resamples"], rows))
L = "luna_medium - luna_none"
items = [
    ("Committed interaction: (PE identical and near-identical) − (PE strongly differentiated)", "F4 contrast low-evidence minus strong pooled", EST, "contrast"),
]
con = pd.read_csv(X / "contrasts.csv")
rows = []
for label, stat_, df in [
    ("Committed interaction, pooled", "F4 contrast low-evidence minus strong pooled", con),
    ("Committed interaction, performance", "F4 contrast low-evidence minus strong PERF", con),
    ("Committed interaction, reputation", "F4 contrast low-evidence minus strong REP", con),
    ("PE, identical and near-identical combined", "F4 PE low-evidence (E,N) pooled", con),
    ("PE, strongly differentiated", "PE strong trend (MA top tertile) | pooled", RCON),
    ("PE, near-identical alone", "PE near-identical (N) | pooled", RCON),
    ("Near-identical minus strongly differentiated", "PE N minus PE strong | pooled", RCON),
    ("Late-high preference in mirror pairs", "F1 P(D) MA pooled", con),
    ("Cue reversal, AX − AY", "F2 AX-AY pooled", con),
]:
    r = get(df, L, stat_, col="contrast")
    rows.append([label, ci(r)])
write("S8b_luna_contrasts", md(["Quantity (reasoning medium − none)", "Difference (95% CI)"], rows))

# S9. Stability and agreement
stab = pd.read_csv(X / "stability.csv").set_index("config")
agr = pd.read_csv(X / "agreement_with_gpt41mini.csv")
rows = []
for c in C.CONFIGS[1:]:
    a = agr[agr.config == c].set_index("component")["same"]
    rows.append([C.SHORT[c], r2(stab.loc[c, "repeat_same"]), r2(stab.loc[c, "order_invariant_share"]),
                 r2(a["MA"]), r2(a["Q"]), r2(a["R"]), r2(a["E"])])
write("S9_stability", md(["System", "Repeat agreement", "Same record in both listing orders", "Agreement with gpt-4.1-mini: mirror pairs", "Cue pairs", "Placement", "Identical"], rows))

# S10. Placement gradient
rows = []
for c in C.CONFIGS:
    for rec in ["PERF", "REP"]:
        rows.append([C.SHORT[c], rec] + [pt(get(EST, c, f"P(D) offset{o} {rec}")) for o in range(4)]
                    + [pt(get(EST, c, f"first-both offset{o} {rec}")) for o in range(4)] + [ci(get(EST, c, f"F6 step S {rec}"))])
write("S10_placement", md(["System", "Record", "P(late-high), offset 0", "1", "2", "3", "First-listed in both, offset 0", "1", "2", "3", "Step S"], rows))

# S11. Joint fits
jf = pd.read_csv(X / "joint_fits.csv")
rows = []
for c in C.CONFIGS:
    for rec in ["PERF", "REP"]:
        j = jf[(jf.config == c) & (jf.record == rec)].set_index("model")
        rows.append([C.SHORT[c], rec] + [f"{j.loc[m, 'daic']:.1f}" if m in j.index else "–" for m in ["slope", "rw", "gate"]]
                    + [r2(j.loc["gate", "alpha"])])
write("S11_joint_fits", md(["System", "Record", "ΔAIC slope", "ΔAIC recency-weighted", "ΔAIC gated", "Gated α"], rows))

# S12. Between-system T − W contrasts
rows = []
for nm in sorted(RCON.contrast.unique()):
    r = get(RCON, nm, "T-W | pooled", col="contrast")
    if r is None:
        continue
    a, b = nm.split(" - ")
    added = nm in {"sonnet55_off - gemini38flash", "haiku55_off - gemini38flash", "sonnet55_off - sol62_medium"}
    rows.append([f"{C.SHORT[a]} − {C.SHORT[b]}" + (" †" if added else ""), ci(r)])
write("S12_tw_contrasts", md(["Contrast", "Difference in T − W (95% CI)"], rows))

# S13. gpt-4.1-mini exploratory experiment (C2) arm A
m = pd.read_csv(C.PROJ / "analysis" / "c2" / "main.csv").set_index("estimate")
rows = []
for rec in ["PERF", "REP"]:
    for dec_ in ["RELY", "ASSIGN"]:
        for s in ["S0", "S1"]:
            v = m.loc[f"A {rec}-{dec_}-{s}: P(Up) - .5"]
            rows.append([rec, dec_, {"S0": "No", "S1": "Yes"}[s], f"{r2(0.5 - v.value)} ({r2(0.5 - v.hi95)}, {r2(0.5 - v.lo95)})"])
write("S13_c2_cells", md(["Record", "Decision", "Fixed-probability statement", "Share choosing the late-high record (95% CI)"], rows))
rows = []
for k in ["A S0: record contrast (REP - PERF), averaged over decisions", "A S0: decision contrast (ASSIGN - RELY), averaged over records",
          "A S0: record x decision interaction", "A S1: record contrast (REP - PERF), averaged over decisions",
          "A S1: decision contrast (ASSIGN - RELY), averaged over records", "A S1: record x decision interaction",
          "A: disclosure contrast (S1 - S0), averaged over records and decisions"]:
    if k not in m.index:
        cand = [i for i in m.index if i.startswith(k[:40])]
        k = cand[0]
    v = m.loc[k]
    rows.append([k.replace("A S0: ", "Without the statement: ").replace("A S1: ", "With the statement: ").replace("A: disclosure contrast (S1 - S0)", "Statement contrast (with minus without)").replace("A: ", ""),
                 f"{r2(v.value)} ({r2(v.lo95)}, {r2(v.hi95)})"])
write("S13b_c2_contrasts", md(["Contrast, in P(choose the record with the final move up)", "Estimate (95% CI)"], rows))
print("tables:", sorted(p.name for p in OUT.iterdir()))

# S17. Agreement among systems in near-identical comparisons, by display order (post hoc)
ag = pd.read_csv(C.DRAFT / "si" / "agreement_near_identical.csv")
rows = []
for _, a in ag.iterrows():
    rows.append([a["set"].replace("eight replication", "Eight replication systems").replace("nine with gpt-4.1-mini", "Nine systems, with gpt-4.1-mini")
                 .replace("six (near-zero strong PE)", "Six systems with near-zero net strongly differentiated PE"),
                 f"{r2(a.agree_Yfirst)} ({r2(a.Yfirst_lo)}, {r2(a.Yfirst_hi)})", f"{r2(a.agree_Ysecond)} ({r2(a.Ysecond_lo)}, {r2(a.Ysecond_hi)})",
                 f"{r2(a['diff'])} ({r2(a.diff_lo)}, {r2(a.diff_hi)})", f"{int(a.unanimous_Yfirst)} / {int(a.unanimous_Ysecond)} of {int(a.histories)}",
                 f"{r2(a.shareY_Yfirst)} / {r2(a.shareY_Ysecond)}"])
write("S17_agreement", md(["Systems", "Mean pairwise agreement, Y first", "Y second", "Difference", "Comparisons with all systems choosing alike, Y first / Y second", "Share choosing Y, Y first / Y second"], rows))

# S17b. Majority verdict across listing orders (post hoc)
mv = pd.read_csv(C.DRAFT / "si" / "majority_verdict.csv")
rows = []
for _, a in mv.iterrows():
    rows.append([a.panel.replace("eight replication", "Eight replication systems").replace("nine with gpt-4.1-mini", "Nine systems, with gpt-4.1-mini")
                 .replace("seven without", "Seven systems, without"),
                 a.set[0].upper() + a.set[1:], int(a.comparisons), int(a.kept), int(a["tie one"]), int(a["tie both"]),
                 int(a["reversed first"]), int(a["reversed second"]),
                 f"{r2(a.share_reversed)} ({r2(a.share_reversed_lo)}, {r2(a.share_reversed_hi)})"])
write("S17b_majority", md(["Systems", "Comparison type", "Comparisons", "Majority kept", "Tie in one order", "Tie in both orders",
                           "Reversed, first-listed chosen in both", "Reversed, second-listed chosen in both", "Share reversed (95% CI)"], rows))

# S18/S19. Replication assessment against the prospective commitments
RS = pd.read_csv(C.DRAFT / "si" / "replication_summary.csv")
def rs_table(name, stats, heads):
    rows = []
    for cfg in RS.config.unique():
        cells = [C.SHORT[cfg] + (" (exploratory reference)" if cfg == "gpt41mini" else "")]
        for st in stats:
            r = RS[(RS.config == cfg) & (RS.stat == st)].iloc[0]
            code = "" if r.category == "reference" else f" {r.category}"
            cells.append(f"{ci(r)}{code}")
        rows.append(cells)
    write(name, md(["System"] + heads, rows))
rs_table("S18_replication_central",
         ["F1 P(D) MA pooled", "F1 trend gradient (t3-t1) pooled", "F2 AX-AY pooled",
          "F4 contrast low-evidence minus strong pooled", "F7 first-listed share E pooled", "F7 first-both share N pooled"],
         ["1. P(late-high) − .5", "1. Trend gradient", "2. AX − AY", "4. Similarity contrast in position effect",
          "7. First-listed, identical", "7. First-listed in both orders, near-identical"])
rs_table("S19_replication_secondary",
         ["F3 T-N pooled", "F3 W-N pooled", "F3 T-W pooled", "F5 placement (off0,1 minus off2,3) PERF",
          "F5 interaction PERF minus REP", "F6 step S PERF"],
         ["3. T − N", "3. W − N", "3. T − W", "5. Placement, performance", "5. Performance minus reputation", "6. Step S, performance"])
