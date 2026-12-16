"""C2 pilot (smoke test) report (r4, 2026-12-11). Not frozen.

    python3 c2smoke_report.py [--logdir DIR] [--out FILE]

Scores the 30 comprehension items against the manifest's expected answers, reports parsing,
truncation, and transport behavior for the 44 coverage requests, and projects the main study's
cost from the observed token counts of the coverage requests only. It reports. It does not apply pass/fail gates: the r3 reference
thresholds (six of six per comprehension type, 95% first-attempt parse) are printed for reading.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import c2analysis as AN
import c2exec

ROOT = Path(__file__).resolve().parent.parent


def _txt(x) -> str:
    """Response text for display. Missing text (None or NaN from pandas) is shown as empty (GPT Round 17, A)."""
    return x if isinstance(x, str) else ""
PRICE_IN, PRICE_OUT = c2exec.PRICE_IN, c2exec.PRICE_OUT


def score(entries, records) -> dict:
    """Returns per-item correctness for comprehension, parse statistics, and token usage."""
    df = AN.build_table(entries, records)
    E = {e["id"]: e for e in entries}
    comp = []
    for _, r in df[df["arm"] == "K"].iterrows():
        e = E[r["id"]]
        got = r.get("answer")
        if e["response_type"] == "choice" and "roles" not in e:
            got = r.get("answer")
        ok = got is not None and got == got and (float(got) == float(e["expect"]) if e["response_type"] == "number"
                                                 else got == e["expect"])
        comp.append(dict(id=r["id"], item=e["item"], decision=e.get("decision"), expect=e["expect"],
                         answer=got if got == got else None, correct=bool(ok), status=r["status"], text=_txt(r.get("text"))))
    cov = df[df["arm"] != "K"]
    resp = [x for x in records if x.get("kind") == "response" and x["status"] not in AN.IGNORED]
    toks, comp_toks = defaultdict(list), defaultdict(list)
    for x in resp:
        u = x.get("usage") or {}
        if "completion_tokens" in u:
            # Round 17, D: the projection uses coverage requests only. Comprehension items are shorter prompts with
            # short answers, and their role items share the "choice" type with main-study requests.
            dest = comp_toks if E[x["id"]]["block"] == "K" else toks
            dest[E[x["id"]]["response_type"]].append((u["prompt_tokens"], u["completion_tokens"],
                                                      len(json.dumps(E[x["id"]]["request"]["messages"]))))
    return dict(df=df, comp=comp, cov=cov, toks=toks, comp_toks=comp_toks, resp=resp)


def project_main(toks, main_entries):
    """Main-study cost from observed tokens: input via observed tokens per message character,
    output via the observed mean completion tokens of the same response type."""
    all_t = [t for v in toks.values() for t in v]
    if not all_t:
        return None
    per_char = sum(t[0] for t in all_t) / sum(t[2] for t in all_t)
    out_mean = {k: sum(t[1] for t in v) / len(v) for k, v in toks.items()}
    total = 0.0
    for e in main_entries:
        chars = len(json.dumps(e["request"]["messages"]))
        total += chars * per_char * PRICE_IN + out_mean.get(e["response_type"], out_mean.get("choice", 500)) * PRICE_OUT
    return dict(per_char=per_char, out_mean=out_mean, expected=total)


def report(logdir: Path) -> str:
    entries = AN.load_manifest(ROOT / "design" / "c2_smoke_manifest.jsonl")
    main_entries = AN.load_manifest(ROOT / "design" / "c2_manifest.jsonl")
    logs = sorted(logdir.glob("responses*.jsonl"))
    allrec = [r for p in logs for r in c2exec.load_log(p)]
    import smrunner
    ver = AN.verify_responses(entries, allrec, "c2_smoke", smrunner.file_sha256(ROOT / "design" / "c2_smoke_manifest.jsonl"),
                              c2exec.PINNED)
    s = score(entries, [r for r in allrec if r.get("kind") == "response"])
    L = ["# C2 pilot report", "", f"Logs: {', '.join(p.name for p in logs)}", "",
         f"Log verification (manifest, payload hashes, pinned model, reparse, duplicates): passed, {ver}.", ""]
    spent = c2exec.spent_from(allrec)
    errs = [r for r in allrec if r["kind"] == "transport_error"]
    L += [f"Charged spend (recorded costs plus worst-case charges): ${spent:.4f}. Transport errors: {len(errs)} "
          f"({dict(Counter(r.get('http_status') for r in errs))}).", ""]
    L += ["## Comprehension", "", "| Item | Correct | Of | Reference |", "|---|---|---|---|"]
    by = defaultdict(list)
    for c in s["comp"]:
        by[c["item"] if c["item"] != "role" else f"role ({c['decision']})"].append(c["correct"])
    for k, v in by.items():
        L.append(f"| {k} | {sum(v)} | {len(v)} | r3 reference: all correct |")
    L += ["", "Incorrect or unparsed items, with the response text:", ""]
    for c in s["comp"]:
        if not c["correct"]:
            L += [f"- {c['id']}: expected {c['expect']}, got {c['answer']} ({c['status']})", "", "```",
                  _txt(c["text"])[:1500], "```", ""]
    cov = s["cov"]
    n = len(cov)
    L += ["## Coverage requests", "",
          f"- Parsed on the first attempt: {int(cov['first_ok'].sum())} of {n} (r3 reference: at least 95%).",
          f"- Parsed after the re-ask: {int((cov['retry_used'] == 1).sum())}. Unparsed: {int(cov['status'].ne('ok').sum())}.",
          f"- Status counts: {dict(Counter(cov['status']))}.",
          f"- Finish reason 'length' (truncated at 2,048 tokens): {sum(1 for r in s['resp'] if r.get('finish_reason') == 'length')}."]
    fc = cov[cov["kind"] == "forecast"]
    if len(fc) and "fc_U" in fc:
        vals = fc[["fc_U", "fc_D"]].stack()
        L.append(f"- Forecast values: {len(vals)} parsed, range {vals.min():.0f} to {vals.max():.0f}.")
    L += ["", "## Tokens and projected main-study cost", "", "Coverage requests (the basis of the projection):", ""]
    for k, v in s["toks"].items():
        outs = sorted(t[1] for t in v)
        L.append(f"- {k}: {len(v)} responses, completion tokens mean {sum(outs) / len(outs):.0f}, max {outs[-1]}.")
    L += ["", "Comprehension items (not used in the projection):", ""]
    for k, v in s["comp_toks"].items():
        outs = sorted(t[1] for t in v)
        L.append(f"- {k}: {len(v)} responses, completion tokens mean {sum(outs) / len(outs):.0f}, max {outs[-1]}.")
    pr = project_main(s["toks"], main_entries)
    if pr:
        L += ["", f"Projected main-study cost (7,344 requests): ${pr['expected']:.2f} with no re-asks, "
                  f"${pr['expected'] * 1.05:.2f} with a 5% re-ask allowance, against the $12 ceiling ($1.50 for each of "
                  f"8 shards). Input tokens per message character: {pr['per_char']:.3f}. Specification estimate: about "
                  f"$6.80 base and $7.14 with the allowance."]
    L += ["", "## Coverage responses by arm", ""]
    for _, r in cov.iterrows():
        L += [f"### {r['id']}  ({r['status']}, chose role {r.get('role')})", "", "```", _txt(r.get("text"))[:1200], "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default=str(ROOT / "data" / "c2_smoke"))
    ap.add_argument("--out", default=str(ROOT / "data" / "c2_smoke" / "pilot_report.md"))
    a = ap.parse_args()
    txt = report(Path(a.logdir))
    Path(a.out).write_text(txt)
    print(txt[:3000])


if __name__ == "__main__":
    main()
