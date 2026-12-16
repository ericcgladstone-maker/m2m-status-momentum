"""C2 analysis pipeline (r4, 2026-12-11). Not frozen. Discovery-oriented: it produces estimates,
intervals, and descriptive tables, and imposes no hypothesis hierarchy or classification rule.

    python3 c2analysis.py --stage c2 [--logdir DIR] [--out DIR] [--B 1999]

Data reconstruction
  Before any table is built, verify_responses checks every response against the manifest (study, digest,
  request ID, payload hash), the pinned model, and an independent reparse of its raw text, and rejects duplicate
  analyzed responses. Only a partial final log line is tolerated (GPT Round 17, B).
  One row per manifest entry. Responses come from every responses*.jsonl log of the stage.
  Records with status transport_failed or model_mismatch are ignored (those requests were resent).
  The analyzed answer is the first attempt if it parsed, otherwise the re-ask if it parsed,
  otherwise the row is missing with the last failure status (or not_run). The chosen label is
  mapped to its role through the manifest's roles map, and to its display position through
  the manifest's candidates list, which is the displayed order.

Uncertainty
  Cluster bootstrap. One resample of clusters is drawn per replicate and every cell is computed
  on that same resample, so contrasts between cells that share clusters are paired. Clusters:
  history core (arms A, B, C, E pairs, G), choice-set triple (arm F), request (D, E triples).
  The cell estimate is the mean over clusters of each cluster's mean (so a core counts once
  whatever the number of orders observed). Intervals are bootstrap percentile intervals.

Main estimates (arm A unless stated)
  P(Up) - .5 by cell; record, decision, and disclosure contrasts and the record x decision
  interaction; displacement (late A minus early C, same cores); wording; core-level heterogeneity;
  position and label preferences (all arms); B and D shares; E calibration; F conditional logit;
  G forecasts; missingness bounds and first-attempt-only estimates.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RECORDS, DECISIONS, DISCLOSURES, WORDINGS = ["PERF", "REP"], ["RELY", "ASSIGN"], ["S0", "S1"], ["W1", "W2", "W3"]
CELLS = [f"{r}-{d}-{s}" for r, d, s in itertools.product(RECORDS, DECISIONS, DISCLOSURES)]
S0 = [c for c in CELLS if c.endswith("S0")]
IGNORED = ("transport_failed", "model_mismatch")


# ---------------------------------------------------------------- reconstruction
def load_manifest(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


class LogIntegrityError(RuntimeError):
    pass


def load_records(paths) -> list[dict]:
    """Every record of every log. Only an unreadable final line (the partial write of a killed process) is
    tolerated. An unreadable line anywhere else is corruption and raises LogIntegrityError (GPT Round 17, B)."""
    out = []
    for p in paths:
        lines = Path(p).read_text().splitlines()
        last = max((n for n, l in enumerate(lines) if l.strip()), default=-1)
        for n, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if n != last:
                    raise LogIntegrityError(f"{Path(p).name}: unreadable line {n + 1} is not the final line")
    return out


def load_responses(paths) -> list[dict]:
    return [r for r in load_records(paths) if r.get("kind") == "response"]


def verify_responses(entries: list[dict], records: list[dict], study: str, digest: str, pinned: str) -> dict:
    """Independent provenance and parse check of a response log before analysis (GPT Round 17, B). The runner
    performs its own checks, but the analysis does not assume that every log supplied to it passed them.
      - every response belongs to this study and manifest digest, names a manifest request, and carries that
        request's payload hash
      - every analyzed response (status not ignored) came from the pinned model
      - the raw text is reparsed with c2parse, and the reparsed value and status must equal the recorded ones
      - at most one analyzed response per (request, attempt): a later duplicate never silently replaces an earlier
    Raises LogIntegrityError listing the first problems. Returns counts."""
    import c2parse
    import smrunner
    E = {e["id"]: e for e in entries}
    expected = {i: smrunner.payload_hash(smrunner.translate(e["request"])) for i, e in E.items()}
    problems, seen = [], {}
    n = 0
    for r in records:
        if r.get("kind") != "response":
            continue
        rid = r.get("id")
        if r.get("study") != study or r.get("manifest_sha256") != digest:
            problems.append(f"{rid}: study or manifest digest differs")
            continue
        if rid not in E:
            problems.append(f"{rid}: not a request of this manifest")
            continue
        if r.get("payload_sha256") != expected[rid]:
            problems.append(f"{rid}: payload hash does not match the manifest request")
        if r["status"] in IGNORED:
            continue
        n += 1
        key = (rid, r.get("retry"))
        if key in seen:
            problems.append(f"{rid} retry {r.get('retry')}: duplicate analyzed response")
        seen[key] = r
        if r.get("returned_model") != pinned:
            problems.append(f"{rid}: returned model {r.get('returned_model')!r} is not {pinned}")
        text = r.get("text")
        if not isinstance(text, str):
            problems.append(f"{rid}: response text missing")
            continue
        v, st = c2parse.parse(E[rid], text)
        if st != r["status"] or v != r.get("value"):
            problems.append(f"{rid} retry {r.get('retry')}: recorded ({r.get('value')!r}, {r['status']}) "
                            f"but the text parses to ({v!r}, {st})")
    if problems:
        raise LogIntegrityError(f"{len(problems)} problems, e.g. " + " | ".join(problems[:5]))
    return dict(analyzed_responses=n, requests_with_responses=len({k[0] for k in seen}))


def build_table(entries: list[dict], responses: list[dict]) -> pd.DataFrame:
    by = {}
    for r in responses:
        if r["status"] in IGNORED:
            continue
        if r["retry"] in by.get(r["id"], {}):                  # verify_responses rejects these before analysis
            raise LogIntegrityError(f"{r['id']} retry {r['retry']}: duplicate analyzed response")
        by.setdefault(r["id"], {})[r["retry"]] = r
    rows = []
    for e in entries:
        assert [e["roles"][l] for l in e["candidates"]] == e["display_order"] if "roles" in e else True
        got = by.get(e["id"], {})
        use, status, retry_used = None, "not_run", None
        for k in (0, 1):
            if k in got:
                status = got[k]["status"]
                if got[k]["status"] == "ok":
                    use, retry_used = got[k], k
                    break
        row = dict(id=e["id"], arm=e["block"], kind=e["response_type"], record=e.get("record"),
                   decision=e.get("decision"), disclosure=e.get("disclosure"), wording=e.get("wording"),
                   pair_id=e.get("pair_id"), C=e.get("C"), calib=e.get("calib"), triple=e.get("triple"),
                   n_alt=len(e["candidates"]) if e.get("candidates") else None, status=status,
                   retry_used=retry_used, first_ok=0 in got and got[0]["status"] == "ok",
                   attempts=len(got), item=e.get("item"), expect=e.get("expect"))
        row["cell"] = "-".join(x for x in (row["record"], row["decision"], row["disclosure"]) if x)
        if use is None and got:                                # keep the last failed text for reporting (Round 17, A)
            last = got[max(got)]
            t = last.get("text")
            row["text"] = t if isinstance(t, str) else None
        if use is not None:
            u = use.get("usage") or {}
            row.update(in_tokens=u.get("prompt_tokens"), out_tokens=u.get("completion_tokens"), cost=use.get("cost"),
                       finish_reason=use.get("finish_reason"), text=use.get("text", use.get("raw")))
            v = use["value"]
            if e["response_type"] == "choice" and "roles" in e:
                row.update(label=v, role=e["roles"][v], pos=e["candidates"].index(v),
                           alpha_first=v == min(e["candidates"]))
            elif e["response_type"] == "forecast":
                for lab, val in v.items():
                    row[f"fc_{e['roles'][lab]}"] = val
            else:
                row["answer"] = v
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bootstrap engine
class Boot:
    """Cluster bootstrap over a set of named columns. add(name, df, cluster, y) registers a
    column: per-cluster mean of y, with clusters absent from df left missing. All columns share
    one resampling of the union of clusters, so contrasts are paired where clusters are shared."""

    def __init__(self, B: int = 1999, seed: int = 20261214):
        self.B, self.seed, self.cols, self.data = B, seed, [], {}

    def add(self, name, df, cluster, y):
        d = df.loc[df[y].notna(), [cluster, y]]
        self.cols.append(name)
        self.data[name] = d.groupby(cluster)[y].mean()

    def run(self):
        clusters = sorted(set().union(*[set(s.index) for s in self.data.values()]), key=str) if self.data else []
        K = len(clusters)
        idx = {c: i for i, c in enumerate(clusters)}
        M = np.full((K, len(self.cols)), np.nan)
        for j, n in enumerate(self.cols):
            for c, v in self.data[n].items():
                M[idx[c], j] = v
        mask = ~np.isnan(M)
        Mf = np.where(mask, M, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.point = Mf.sum(0) / mask.sum(0)
        rng = np.random.default_rng(self.seed)
        reps = np.empty((self.B, len(self.cols)))
        for b0 in range(0, self.B, 500):
            nb = min(500, self.B - b0)
            W = rng.multinomial(K, np.full(K, 1 / K), size=nb).astype(float) if K else np.zeros((nb, 0))
            with np.errstate(invalid="ignore", divide="ignore"):
                reps[b0:b0 + nb] = (W @ Mf) / (W @ mask)
        self.reps, self.K = reps, K
        self.n = dict(zip(self.cols, mask.sum(0)))
        return self

    def col(self, name):
        j = self.cols.index(name)
        return self.point[j], self.reps[:, j]

    def est(self, combo: dict, shift: float = 0.0, label: str = "") -> dict:
        """Linear combination sum(w * column) + shift."""
        pt = sum(w * self.col(n)[0] for n, w in combo.items()) + shift
        rp = sum(w * self.col(n)[1] for n, w in combo.items()) + shift
        return summarize(label, pt, rp, n=min(self.n[c] for c in combo))


def summarize(label, pt, rp, n=None) -> dict:
    rp = np.asarray(rp, float)
    ok = rp[~np.isnan(rp)]
    if np.isnan(pt) or len(ok) == 0:
        return dict(estimate=label, value=np.nan, se=np.nan, lo95=np.nan, hi95=np.nan, n_clusters=n)
    return dict(estimate=label, value=float(pt), se=float(ok.std(ddof=1)) if len(ok) > 1 else 0.0,
                lo95=float(np.quantile(ok, .025)), hi95=float(np.quantile(ok, .975)), n_clusters=n)


# ---------------------------------------------------------------- conditional logit (arm F)
TYPE_ATTR = {f"{d}{L}": (L, {"U": 1, "D": -1, "S": 0}[d], int(d == "S")) for L in (70, 75, 80) for d in "UDS"}


def clogit(X: np.ndarray, y: np.ndarray, ridge: float = 0.0, iters: int = 100):
    """X: (n_sets, n_alt, k). y: chosen index per set. Newton-Raphson. Returns beta, se, converged,
    separated. Separation is flagged when the log-likelihood approaches 0 or coefficients diverge."""
    n, J, k = X.shape
    b = np.zeros(k)
    conv = False
    for _ in range(iters):
        v = X @ b
        v -= v.max(1, keepdims=True)
        p = np.exp(v)
        p /= p.sum(1, keepdims=True)
        xbar = (p[:, :, None] * X).sum(1)
        g = (X[np.arange(n), y] - xbar).sum(0) - ridge * b
        d = X - xbar[:, None, :]
        H = -np.einsum("nj,njk,njl->kl", p, d, d) - ridge * np.eye(k)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b = b - step
        if np.max(np.abs(step)) < 1e-8:
            conv = True
            break
        if np.max(np.abs(b)) > 50:
            break
    v = X @ b
    v -= v.max(1, keepdims=True)
    p = np.exp(v)
    p /= p.sum(1, keepdims=True)
    ll = float(np.log(p[np.arange(n), y]).sum())
    xbar = (p[:, :, None] * X).sum(1)
    d = X - xbar[:, None, :]
    H = np.einsum("nj,njk,njl->kl", p, d, d) + ridge * np.eye(k)
    try:
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    separated = (not conv) or ll > -1e-3 * n or np.max(np.abs(b)) > 15
    return b, se, conv, separated


def f_design(df_f: pd.DataFrame, entries_by_id: dict):
    """Rows of arm F with a choice -> X (n, 3, 5): level in points (centered at 75), direction d,
    steady S, and display-position dummies for positions 2 and 3. y = chosen alternative index."""
    X, y, cl = [], [], []
    for _, r in df_f[df_f["role"].notna()].iterrows():
        e = entries_by_id[r["id"]]
        alts = []
        for pos, lab in enumerate(e["candidates"]):
            L, d, s = TYPE_ATTR[e["roles"][lab]]
            alts.append([L - 75, d, s, pos == 1, pos == 2])
        X.append(alts)
        y.append(e["candidates"].index(r["label"]))
        cl.append(r["triple"])
    return np.array(X, float).reshape(-1, 3, 5), np.array(y, int), np.array(cl)


F_NAMES = ["beta_level_per_point", "beta_direction", "beta_steady", "beta_pos2", "beta_pos3"]


def f_estimates(X, y, cl, B, seed, label):
    if len(y) == 0:
        return []
    b, se, conv, sep = clogit(X, y)
    out = [dict(estimate=f"{label} {n}", value=float(b[i]), se_model=float(se[i]), converged=conv, separated=sep,
                note="separated or not converged: the coefficient is not a finite-sample estimate and is not interpreted"
                if (sep or not conv) else "")
           for i, n in enumerate(F_NAMES)]
    exch = 2 * b[1] / b[0] if b[0] != 0 else np.nan
    rng = np.random.default_rng(seed)
    trip = np.unique(cl)
    groups = {t: np.where(cl == t)[0] for t in trip}
    reps = []
    for _ in range(B):
        take = np.concatenate([groups[t] for t in rng.choice(trip, len(trip))])
        bb, _, cv, sp = clogit(X[take], y[take])
        reps.append(np.append(bb, 2 * bb[1] / bb[0] if bb[0] != 0 else np.nan) if not sp else np.full(6, np.nan))
    reps = np.array(reps).reshape(-1, 6)
    n_sep = int(np.isnan(reps[:, 0]).sum())
    for i, row in enumerate(out):
        s = summarize("", row["value"], reps[:, i])
        row.update(se_boot=s["se"], lo95=s["lo95"], hi95=s["hi95"], boot_separated=n_sep)
    s = summarize("", exch, reps[:, 5])
    lev_ci = (out[0]["lo95"], out[0]["hi95"])
    # Round 17, C: a missing (NaN) interval must never count as excluding zero. Require finite endpoints for the
    # level coefficient and for the exchange value itself, and withhold the value for a separated fit.
    finite = all(np.isfinite(x) for x in (*lev_ci, s["lo95"], s["hi95"], exch))
    identified = (not sep) and finite and not (lev_ci[0] <= 0 <= lev_ci[1])
    out.append(dict(estimate=f"{label} up_over_down_in_level_points", value=float(exch) if identified else np.nan,
                    lo95=s["lo95"] if identified else np.nan, hi95=s["hi95"] if identified else np.nan,
                    note="" if identified else "not identified: fit separated, an interval endpoint not finite, or the level "
                                                "coefficient interval includes zero"))
    return out


# ---------------------------------------------------------------- analysis
def analyze(df: pd.DataFrame, entries: list[dict], B: int = 1999, seed: int = 20261214, f_boot: int | None = None) -> dict:
    E = {e["id"]: e for e in entries}
    res = {}
    choice = df[df["kind"] == "choice"].copy()
    choice["U"] = (choice["role"] == "U").astype(float).where(choice["role"].notna())
    for r in ("D", "S"):
        choice[r] = (choice["role"] == r).astype(float).where(choice["role"].notna())
    choice["first"] = (choice["pos"] == 0).astype(float).where(choice["pos"].notna())
    choice["alpha"] = choice["alpha_first"].astype(float).where(choice["role"].notna()) if "alpha_first" in choice else np.nan
    A, Cc = choice[choice["arm"] == "A"], choice[choice["arm"] == "C"]
    sub_cores = set(Cc["pair_id"].dropna())

    # --- arms A and C, one bootstrap so that all contrasts are paired by core
    bt = Boot(B, seed)
    for c in CELLS:
        bt.add(f"A|{c}", A[A["cell"] == c], "pair_id", "U")
        for w in WORDINGS:
            bt.add(f"A|{c}|{w}", A[(A["cell"] == c) & (A["wording"] == w)], "pair_id", "U")
    for c in S0:
        bt.add(f"Asub|{c}", A[(A["cell"] == c) & A["pair_id"].isin(sub_cores)], "pair_id", "U")
        bt.add(f"C|{c}", Cc[Cc["cell"] == c], "pair_id", "U")
    bt.run()
    rows = []
    for c in CELLS:
        rows.append(bt.est({f"A|{c}": 1}, -.5, f"A {c}: P(Up) - .5"))
    for s in DISCLOSURES:
        k = lambda r, d: f"A|{r}-{d}-{s}"
        rows.append(bt.est({k("REP", "RELY"): .5, k("REP", "ASSIGN"): .5, k("PERF", "RELY"): -.5, k("PERF", "ASSIGN"): -.5},
                           0, f"A {s}: record contrast (REP - PERF), averaged over decisions"))
        rows.append(bt.est({k("PERF", "ASSIGN"): .5, k("REP", "ASSIGN"): .5, k("PERF", "RELY"): -.5, k("REP", "RELY"): -.5},
                           0, f"A {s}: decision contrast (ASSIGN - RELY), averaged over records"))
        rows.append(bt.est({k("REP", "ASSIGN"): 1, k("REP", "RELY"): -1, k("PERF", "ASSIGN"): -1, k("PERF", "RELY"): 1},
                           0, f"A {s}: record x decision interaction"))
    for r, d in itertools.product(RECORDS, DECISIONS):
        rows.append(bt.est({f"A|{r}-{d}-S1": 1, f"A|{r}-{d}-S0": -1}, 0, f"A {r}-{d}: disclosure contrast (S1 - S0)"))
    rows.append(bt.est({f"A|{c}": .25 for c in CELLS if c.endswith("S1")} | {f"A|{c}": -.25 for c in S0}, 0,
                       "A: disclosure contrast (S1 - S0), averaged over cells"))
    for c in S0:
        rows.append(bt.est({f"C|{c}": 1}, -.5, f"C {c} (early placement): P(Up) - .5"))
        rows.append(bt.est({f"Asub|{c}": 1, f"C|{c}": -1}, 0, f"{c}: displacement contrast (late - early), same 72 cores"))
    rows.append(bt.est({f"Asub|{c}": .25 for c in S0} | {f"C|{c}": -.25 for c in S0}, 0,
                       "S0: displacement contrast (late - early), averaged over cells"))
    for c in CELLS:
        for w in WORDINGS:
            rows.append(bt.est({f"A|{c}|{w}": 1}, -.5, f"A {c} {w}: P(Up) - .5"))
    res["main"] = pd.DataFrame(rows)
    res["wording_wald"] = pd.DataFrame([wording_wald(bt, c) for c in CELLS])

    # --- first-attempt-only and missingness bounds (arm A)
    first = A.copy()
    first.loc[first["retry_used"] != 0, "U"] = np.nan
    bf = Boot(B, seed)
    for c in CELLS:
        bf.add(f"A|{c}", first[first["cell"] == c], "pair_id", "U")
    bf.run()
    miss = []
    for c in CELLS:
        a = A[A["cell"] == c]
        y, m, N = int((a["U"] == 1).sum()), int(a["U"].isna().sum()), len(a)
        miss.append(dict(cell=c, N=N, answered=N - m, missing=m, recovered_by_reask=int((a["retry_used"] == 1).sum()),
                         complete_case=bt.col(f"A|{c}")[0] - .5, first_attempt_only=bf.col(f"A|{c}")[0] - .5,
                         bound_low=y / N - .5 if N else np.nan, bound_high=(y + m) / N - .5 if N else np.nan))
    res["missing_A"] = pd.DataFrame(miss)
    res["status"] = df.groupby(["arm", "status"]).size().unstack(fill_value=0)

    # --- core-level heterogeneity (arm A)
    core = A[A["U"].notna()].groupby(["cell", "pair_id"]).agg(pU=("U", "mean"), n=("U", "size"), C=("C", "first"),
                                                              wording=("wording", "first")).reset_index()
    res["core_level"] = core
    het = []
    for c in CELLS:
        k = core[(core["cell"] == c) & (core["n"] == 2)]
        het.append(dict(cell=c, cores_both_orders=len(k), both_up=float((k["pU"] == 1).mean()) if len(k) else np.nan,
                        split=float((k["pU"] == .5).mean()) if len(k) else np.nan,
                        both_down=float((k["pU"] == 0).mean()) if len(k) else np.nan))
    res["heterogeneity"] = pd.DataFrame(het)
    res["by_level"] = core.groupby(["cell", "C"])["pU"].agg(["mean", "size"]).reset_index()

    # --- position and label preference, all choice arms
    pos = []
    for (arm, n_alt), g in choice[choice["role"].notna()].groupby(["arm", "n_alt"]):
        for p in range(int(n_alt)):
            pos.append(dict(arm=arm, n_alt=int(n_alt), position=p + 1, share=float((g["pos"] == p).mean()), n=len(g)))
        pos.append(dict(arm=arm, n_alt=int(n_alt), position="alphabetically first label",
                        share=float(g["alpha_first"].mean()), n=len(g)))
    res["position"] = pd.DataFrame(pos)

    # --- arms B and D: role shares
    out = []
    Bb, Dd = choice[choice["arm"] == "B"], choice[choice["arm"] == "D"]
    bb = Boot(B, seed + 1)
    for c in CELLS:
        for r in "UDS":
            bb.add(f"B|{c}|{r}", Bb[Bb["cell"] == c], "pair_id", r)
    for c in S0:
        for r in "UDS":
            bb.add(f"D|{c}|{r}", Dd[Dd["cell"] == c], "id", r)
    if bb.cols:
        bb.run()
        for c in CELLS:
            for r in "UDS":
                out.append(bb.est({f"B|{c}|{r}": 1}, 0, f"B {c}: share {r}"))
            out.append(bb.est({f"B|{c}|U": 1, f"B|{c}|D": -1}, 0, f"B {c}: share U - share D"))
        for c in S0:
            for r in "UDS":
                out.append(bb.est({f"D|{c}|{r}": 1}, 0, f"D {c} (monotone): share {r}"))
    res["shares_BD"] = pd.DataFrame(out)

    # --- arm E: calibration
    Ee = choice[choice["arm"] == "E"]
    cal = []
    for kind, clus in (("pair", "pair_id"), ("triple", "id")):
        g = Ee[(Ee["calib"] == kind) & Ee["pos"].notna()]
        if len(g):
            be = Boot(B, seed + 2)
            be.add("first", g, clus, "first")
            be.add("alpha", g, clus, "alpha")
            be.run()
            cal.append(be.est({"first": 1}, 0, f"E {kind}: share first displayed position (chance {1 / g['n_alt'].iloc[0]:.3f})"))
            cal.append(be.est({"alpha": 1}, 0, f"E {kind}: share alphabetically first label"))
    res["calibration"] = pd.DataFrame(cal)

    # --- arm F: conditional logit per cell, pooled S0 and pooled all
    Ff = choice[choice["arm"] == "F"]
    fb = f_boot if f_boot is not None else min(B, 499)
    frows = []
    for label, sel in [(c, Ff["cell"] == c) for c in CELLS] + [("pooled S0", Ff["disclosure"] == "S0"), ("pooled", Ff["id"].notna())]:
        X, y, cl = f_design(Ff[sel], E)
        frows += f_estimates(X, y, cl, fb, seed + 3, label)
    res["tradeoff"] = pd.DataFrame(frows)
    shares = []
    for _, r in Ff[Ff["role"].notna()].iterrows():
        for lab in E[r["id"]]["candidates"]:
            shares.append(dict(type=E[r["id"]]["roles"][lab], chosen=float(lab == r["label"]), disclosure=r["disclosure"]))
    res["tradeoff_type_shares"] = (pd.DataFrame(shares).groupby(["type", "disclosure"])["chosen"].agg(["mean", "size"]).reset_index()
                                   if shares else pd.DataFrame())

    # --- arm G: forecasts
    G = df[df["arm"] == "G"].copy()
    fc = []
    if "fc_U" in G:
        G["gap"] = G["fc_U"] - G["fc_D"]
        G["fc_U_minus_level"] = G["fc_U"] - G["C"]
        G["fc_D_minus_level"] = G["fc_D"] - G["C"]
        bg = Boot(B, seed + 4)
        gcells = [f"{r}-{s}" for r in RECORDS for s in DISCLOSURES]
        for c in gcells:
            for y in ("gap", "fc_U_minus_level", "fc_D_minus_level"):
                bg.add(f"{c}|{y}", G[G["cell"] == c], "pair_id", y)
        bg.run()
        for c in gcells:
            fc.append(bg.est({f"{c}|gap": 1}, 0, f"G {c}: forecast Up - forecast Down (points)"))
            fc.append(bg.est({f"{c}|fc_U_minus_level": 1}, 0, f"G {c}: forecast Up - shared mean and end level"))
            fc.append(bg.est({f"{c}|fc_D_minus_level": 1}, 0, f"G {c}: forecast Down - shared mean and end level"))
        for r in RECORDS:
            fc.append(bg.est({f"{r}-S1|gap": 1, f"{r}-S0|gap": -1}, 0, f"G {r}: disclosure effect on the forecast gap"))
    res["forecast"] = pd.DataFrame(fc)
    res["table"] = df
    return res


def wording_wald(bt: Boot, cell: str) -> dict:
    """Descriptive Wald statistic for equality of P(Up) across the three wordings in one cell (2 df),
    with the covariance from the bootstrap replicates. Wording is assigned between cores."""
    pts = np.array([bt.col(f"A|{cell}|{w}")[0] for w in WORDINGS])
    reps = np.column_stack([bt.col(f"A|{cell}|{w}")[1] for w in WORDINGS])
    reps = reps[~np.isnan(reps).any(1)]
    Cm = np.array([[1, -1, 0], [0, 1, -1]], float)
    d = Cm @ pts
    if np.isnan(d).any() or len(reps) < 10:
        return dict(cell=cell, wald=np.nan, df=2, p=np.nan, spread=np.nan)
    V = Cm @ np.cov(reps.T) @ Cm.T
    try:
        W = float(d @ np.linalg.solve(V, d))
    except np.linalg.LinAlgError:
        W = np.nan
    return dict(cell=cell, wald=W, df=2, p=math.exp(-W / 2) if W == W else np.nan, spread=float(pts.max() - pts.min()))


# ---------------------------------------------------------------- figures
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color="#e5e5e5", lw=.6)
    ax.set_axisbelow(True)


def figures(res: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = res["main"].set_index("estimate")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ys = np.arange(len(CELLS))[::-1]
    for i, c in enumerate(CELLS):
        r = m.loc[f"A {c}: P(Up) - .5"]
        ax.plot([r.lo95, r.hi95], [ys[i]] * 2, color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(r.value, ys[i], "o", color=BLUE, ms=6, mec="white", mew=1.5, label="Late placement (arm A)" if i == 0 else None)
        k = f"C {c} (early placement): P(Up) - .5"
        if k in m.index and not np.isnan(m.loc[k].value):
            r = m.loc[k]
            ax.plot([r.lo95, r.hi95], [ys[i] - .3] * 2, color=ORANGE, lw=2, solid_capstyle="round")
            ax.plot(r.value, ys[i] - .3, "s", color=ORANGE, ms=6, mec="white", mew=1.5,
                    label="Early placement (arm C)" if c == S0[0] else None)
    ax.axvline(0, color=INK2, lw=.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(CELLS, fontsize=8, color=INK)
    ax.set_xlabel("P(choose Up) - .5, with 95% bootstrap interval", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_cell_effects.png", dpi=200)
    plt.close(fig)

    h = res["heterogeneity"].set_index("cell")
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, c in enumerate(CELLS):
        left = 0
        for col, colr, lab in (("both_up", BLUE, "Up in both orders"), ("split", "#dcdcdc", "Split by order"),
                               ("both_down", ORANGE, "Down in both orders")):
            v = h.loc[c, col]
            v = 0 if np.isnan(v) else v
            ax.barh(ys[i], v, left=left, color=colr, height=.6, edgecolor="white", linewidth=2, label=lab if i == 0 else None)
            left += v
    ax.set_yticks(ys)
    ax.set_yticklabels(CELLS, fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of history cores (arm A, cores observed in both display orders)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.12))
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_core_consistency.png", dpi=200)
    plt.close(fig)

    if len(res["forecast"]):
        f = res["forecast"]
        f = f[f["estimate"].str.contains("forecast Up - forecast Down")].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(5.5, 2.4))
        yy = np.arange(len(f))[::-1]
        for i, r in f.iterrows():
            ax.plot([r.lo95, r.hi95], [yy[i]] * 2, color=BLUE, lw=2)
            ax.plot(r.value, yy[i], "o", color=BLUE, ms=6, mec="white", mew=1.5)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_yticks(yy)
        ax.set_yticklabels([s.split(":")[0].replace("G ", "") for s in f["estimate"]], fontsize=8, color=INK)
        ax.set_xlabel("Forecast for block 12, Up minus Down (percentage points), 95% interval", fontsize=8, color=INK2)
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig_forecast_gap.png", dpi=200)
        plt.close(fig)

    t = res["tradeoff_type_shares"]
    if len(t):
        t = t.groupby("type")["mean"].mean()
        fig, ax = plt.subplots(figsize=(5.5, 2.8))
        for d, colr, off in (("U", BLUE, -1.2), ("S", GRAY, 0), ("D", ORANGE, 1.2)):
            xs = [L + off for L in (70, 75, 80)]
            vs = [t.get(f"{d}{L}", np.nan) for L in (70, 75, 80)]
            ax.bar(xs, vs, width=1.1, color=colr, edgecolor="white", linewidth=2,
                   label={"U": "Up", "S": "Steady", "D": "Down"}[d])
        ax.axhline(1 / 3, color=INK2, lw=.8, ls=":")
        ax.set_xticks([70, 75, 80])
        ax.set_xlabel("Level of the record (mean and final value)", fontsize=8, color=INK2)
        ax.set_ylabel("Share chosen when offered", fontsize=8, color=INK2)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color="#e5e5e5", lw=.6)
        fig.tight_layout()
        fig.savefig(out / "fig_tradeoff_shares.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------- output
def write(res: dict, out: Path, title: str):
    out.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / f"{k}.csv", index=k == "status")
    md = [f"# {title}", "", "Generated by c2analysis.py. Estimates with 95% cluster-bootstrap percentile intervals.", ""]
    for k in ("main", "missing_A", "heterogeneity", "position", "shares_BD", "calibration", "tradeoff", "forecast", "wording_wald"):
        v = res[k]
        if len(v):
            md += [f"## {k}", "", v.to_markdown(index=False, floatfmt=".3f"), ""]
    md += ["## status", "", res["status"].to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(md))
    figures(res, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="c2")
    ap.add_argument("--logdir", default=None, help="directory holding responses*.jsonl (default: data/<stage>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=1999)
    a = ap.parse_args()
    entries = load_manifest(ROOT / "design" / f"{a.stage}_manifest.jsonl")
    logdir = Path(a.logdir) if a.logdir else ROOT / "data" / a.stage
    records = load_records(sorted(logdir.glob("responses*.jsonl")))
    import c2exec
    import smrunner
    ver = verify_responses(entries, records, a.stage, smrunner.file_sha256(ROOT / "design" / f"{a.stage}_manifest.jsonl"),
                           c2exec.PINNED)
    print(f"log verification passed: {ver}")
    df = build_table(entries, [r for r in records if r.get("kind") == "response"])
    res = analyze(df, entries, B=a.B)
    write(res, Path(a.out) if a.out else ROOT / "analysis" / a.stage, f"C2 analysis: {a.stage}")


if __name__ == "__main__":
    main()
