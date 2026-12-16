"""Offline validation of the C2X harness (2026-12-12). No network. Writes design/c2x_validation.md."""
from __future__ import annotations
import json, tempfile, collections
from pathlib import Path
import c2x_exec as E
import c2x_transports as X
import c2exec

ROOT = Path(__file__).resolve().parent.parent
out, fails = [], []


def check(name, cond, detail=""):
    (out if cond else fails).append(f"{'PASS' if cond else 'FAIL'} {name} {detail}")


# 1. Stimulus fidelity, checked against the source manifests read independently of c2x_design
src = {}
for f in ("c2_manifest.jsonl", "c2f_manifest.jsonl"):
    for l in open(ROOT / "design" / f):
        e = json.loads(l)
        src[e["id"]] = e
man = [json.loads(l) for l in open(E.MANIFEST)]
bad = [m["id"] for m in man if src[m["source_id"]]["request"] != m["request"]
       or src[m["source_id"]]["roles"] != m["roles"] or src[m["source_id"]]["display_order"] != m["display_order"]
       or src[m["source_id"]]["candidates"] != m["candidates"]]
check("requests, roles, display order identical to source", not bad, f"{len(bad)} mismatches")
check("all ASSIGN-S0 two-candidate", all(m["decision"] == "ASSIGN" and m["disclosure"] == "S0" and len(m["candidates"]) == 2 for m in man))
rp = [m for m in man if m["component"] == "RP"]
check("repeat block = 96 exact copies", len(rp) == 96 and all(m["request"] == next(x for x in man if x["id"] == m["repeat_of"])["request"] for m in rp))
# both display orders present for every MA/Q/R history
pairs = collections.defaultdict(set)
for m in man:
    if m["component"] in ("MA", "Q", "R"):
        pairs[(m["component"], m["source_id"].rsplit("|", 1)[0], m.get("offset"))].add(tuple(m["display_order"]))
check("both display orders for every paired history", all(len(v) == 2 for v in pairs.values()), f"{len(pairs)} histories")
# first-listed label is the displayed first candidate and appears first in the table
def first_in_table(m):
    txt = m["request"]["messages"][1]["content"]
    rows = [l.split("|")[0].strip() for l in txt.splitlines() if l.count("|") == 11]
    return rows[1] if rows[0] == "Agent" else rows[0]
check("table row order = candidates order", all(first_in_table(m) == m["candidates"][0] for m in man))

# 2. Payload fidelity for every configuration
for cfg, c in X.CONFIGS.items():
    ok = True
    for m in man:
        p = X.payload(cfg, m)
        sys_, usr = m["request"]["messages"][0]["content"], m["request"]["messages"][1]["content"]
        if c["provider"] == "anthropic":
            ok &= p["system"] == sys_ and p["messages"] == [{"role": "user", "content": usr}] and "temperature" not in p
        elif c["provider"] == "gemini":
            ok &= p["systemInstruction"]["parts"][0]["text"] == sys_ and p["contents"][0]["parts"][0]["text"] == usr
        else:
            ok &= p["messages"] == m["request"]["messages"]
    check(f"payload carries original messages exactly [{cfg}]", ok)

# 3. Full mock runs: every answer parsed, thinking never leaks into the answer
for cfg in X.CONFIGS:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "r.jsonl"
        es = E.entries("main")
        E.run(cfg, es, E.MockTransport(cfg), log, 29, "t", "d", sleep=lambda s: None)
        recs = [r for r in c2exec.load_log(log) if r["kind"] == "response"]
        st = collections.Counter(r["status"] for r in recs)
        check(f"mock full run all ok, no thinking leak [{cfg}]", st == {"ok": 1008}, str(dict(st)))
        # parsed value is the label that the mock put in the answer text
        check(f"recorded value matches answer text [{cfg}]", all(r["text"].endswith("CHOICE=" + r["value"]) for r in recs))

# 4. Failure handling (sonnet55_think: largest worst case)
cfg = "sonnet55_think"
es = E.entries("pilot")
w = lambda e: len(X.payload_bytes(X.payload(cfg, e))) * 2e-6 + 16000 * 10e-6


def scen(script, budget=5.0, n=None):
    d = tempfile.mkdtemp()
    log = Path(d) / "r.jsonl"
    err = None
    try:
        E.run(cfg, es[:n] if n else es, E.MockTransport(cfg, script), log, budget, "t", "d", sleep=lambda s: None)
    except Exception as ex:
        err = ex
    return [r for r in c2exec.load_log(log)], err, log


r, err, _ = scen(lambda n: "timeout" if n == 0 else "ok", n=1)
check("timeout charged worst case then retried", err is None and abs(c2exec.spent_from(r) - (w(es[0]) + [x for x in r if x["kind"] == "response"][0]["cost"])) < 1e-9)
r, err, _ = scen(lambda n: "http429" if n == 0 else "ok", n=1)
check("429 unbilled then retried", err is None and [x for x in r if x["kind"] == "transport_error"][0]["possible_cost"] == 0)
r, err, _ = scen(lambda n: "http529" if n == 0 else "ok", n=1)
check("529 overloaded unbilled", err is None and [x for x in r if x["kind"] == "transport_error"][0]["possible_cost"] == 0)
r, err, _ = scen(lambda n: "http400", n=1)
check("400 is fatal, no response", isinstance(err, X.TransportError) and not [x for x in r if x["kind"] == "response"])
r, err, _ = scen(lambda n: "bad_body" if n == 0 else "ok", n=1)
check("unreadable body charged worst case", err is None and [x for x in r if x["kind"] == "transport_error"][0]["possible_cost"] > 0)
r, err, _ = scen(lambda n: "wrong_model", n=1)
check("wrong model stops run, logged", isinstance(err, c2exec.ModelMismatch) and r[-2]["status"] == "model_mismatch")
r, err, _ = scen(lambda n: "snapshot" if n == 0 else "ok", n=2)
check("dated snapshot accepted, then a different identifier stops the run", isinstance(err, c2exec.ModelMismatch))
r, err, _ = scen(lambda n: "refusal" if n == 0 else "ok", n=1)
resp = [x for x in r if x["kind"] == "response"]
check("refusal -> no_choice, one re-ask", err is None and [x["status"] for x in resp] == ["no_choice", "ok"] and resp[0]["finish_reason"] == "refusal")
r, err, _ = scen(lambda n: "truncated", n=1)
resp = [x for x in r if x["kind"] == "response"]
check("truncation -> no_choice twice, kept, not converted", err is None and [x["status"] for x in resp] == ["no_choice", "no_choice"])
r, err, _ = scen(lambda n: "timeout", n=None)
check("5 consecutive transport failures stop the run", isinstance(err, c2exec.TransportStreak))
r, err, log = scen(lambda n: "ok", budget=0.2)
check("budget stops before send; spent <= budget", isinstance(err, c2exec.BudgetExceeded) and c2exec.spent_from(r) <= 0.2)
# resume: completed items are not resent
n_before = len([x for x in r if x["kind"] == "response"])
t2 = E.MockTransport(cfg)
try:
    E.run(cfg, es, t2, log, 0.2, "t", "d", sleep=lambda s: None)
except c2exec.BudgetExceeded:
    pass
check("resume sends nothing already answered", len(t2.calls) == 0)
# interruption between send and log is charged on resume
class Interrupt:
    def send(self, body):
        raise KeyboardInterrupt
d = tempfile.mkdtemp(); log = Path(d) / "r.jsonl"
try:
    E.run(cfg, es[:1], Interrupt(), log, 5, "t", "d")
except KeyboardInterrupt:
    pass
check("interrupted attempt charged worst case", abs(c2exec.spent_from(c2exec.load_log(log)) - w(es[0])) < 1e-9)
# provenance: a log from another config is refused
try:
    E.run("haiku55_off", es[:1], E.MockTransport("haiku55_off"), log, 5, "other", "d")
    check("foreign log refused", False)
except c2exec.ProvenanceError:
    check("foreign log refused", True)

# 5. Pilot coverage
pc = collections.Counter((e["component"], e["record"]) for e in E.entries("pilot"))
check("pilot = 2 per component x record (non-repeat)", len(E.entries("pilot")) == 16 and set(pc.values()) == {2}, str(dict(pc)))

txt = "# C2X harness validation (offline)\n\n" + "\n".join(f"- {x}" for x in fails + out) + f"\n\n{len(out)} passed, {len(fails)} failed.\n"
(ROOT / "design" / "c2x_validation.md").write_text(txt)
print(txt)
