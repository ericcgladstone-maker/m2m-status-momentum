"""C2 power and error-rate simulation (r3, 2026-12-11, after GPT Round 15). Offline, no requests.

Response model. For core h in cell c, the probability of choosing Up is
    p_hc = Phi(mu_c + w_W(h) + sigma * (sqrt(rho) * z_h + sqrt(1 - rho) * z_hc)),
with z ~ N(0, 1). sigma sets how deterministic histories are (sigma = 5 means nearly every
history is answered the same way almost always). rho is the correlation of a history's
tendency across the four cells. w is a wording effect (sigma_w), shared by the cores assigned
that wording. mu_c is set exactly so that the population mean of p equals .5 + Delta_c in the
absence of wording effects: E[Phi(mu + sigma Z)] = Phi(mu / sqrt(1 + sigma^2)).
Each core gives two responses per cell (both display orders), Bernoulli(p_hc).

Estimator, as specified for c2analysis.py: the cell mean of core-level means minus .5, with
the core as the resampling unit. This simulation uses the normal approximation to the core
cluster bootstrap (checked against the bootstrap in `bootstrap_check`). The confirmatory family
is the four S0 cells plus I = (RA - RL) - (PA - PL), with Holm across the five. Equivalence
uses two one-sided tests at .05 (90% CI within +/-.10), cell by cell and jointly (all four).

    python3 c2power.py   writes design/c2_power.json and prints a summary
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
CELLS = ["PL", "PA", "RL", "RA"]
BOUND = .10


def simulate(H, deltas, sigma, rho, sigma_w, rng):
    """Returns core-level means y[h, c] for the four S0 cells."""
    mu = np.array([np.sqrt(1 + sigma ** 2) * norm.ppf(.5 + d) for d in deltas])
    wvals = rng.normal(0, sigma_w, 3) if sigma_w else np.zeros(3)
    w = wvals[np.arange(H) % 3]
    zh = rng.normal(size=(H, 1))
    zc = rng.normal(size=(H, 4))
    p = norm.cdf(mu[None, :] + w[:, None] + sigma * (np.sqrt(rho) * zh + np.sqrt(1 - rho) * zc))
    return rng.binomial(2, p) / 2


def holm(pvals, alpha=.05):
    order = np.argsort(pvals)
    rej = np.zeros(len(pvals), bool)
    for k, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - k):
            rej[i] = True
        else:
            break
    return rej


def analyze(y):
    H = y.shape[0]
    est = y.mean(0) - .5
    se = y.std(0, ddof=1) / np.sqrt(H)
    d = (y[:, 3] - y[:, 2]) - (y[:, 1] - y[:, 0])
    I, seI = d.mean(), d.std(ddof=1) / np.sqrt(H)
    z = np.append(est / se, I / seI)
    rej = holm(2 * norm.sf(np.abs(z)))
    eq = np.abs(est) + norm.ppf(.95) * se < BOUND
    return est, I, rej, eq


def scenario(H, deltas, sigma, rho, sigma_w, nsim, rng):
    rej = np.zeros(5)
    eq = np.zeros(4)
    joint_eq = 0
    realized = np.zeros(4)
    for _ in range(nsim):
        y = simulate(H, deltas, sigma, rho, sigma_w, rng)
        est, I, r, e = analyze(y)
        rej += r
        eq += e
        joint_eq += e.all()
        realized += est
    return dict(reject=(rej / nsim).round(3).tolist(), equivalent=(eq / nsim).round(3).tolist(),
                joint_equivalence=round(joint_eq / nsim, 3), mean_estimate=(realized / nsim).round(3).tolist())


def bootstrap_check(H=288, sigma=1.5, rho=.5, B=999, reps=40, seed=11):
    """Ratio of core-bootstrap SE to the normal-approximation SE for the cell mean and for I."""
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(reps):
        y = simulate(H, [0, 0, 0, .1], sigma, rho, 0, rng)
        d = (y[:, 3] - y[:, 2]) - (y[:, 1] - y[:, 0])
        idx = rng.integers(0, H, (B, H))
        bc = y[idx, 3].mean(1).std()
        bi = d[idx].mean(1).std()
        ratios.append((bc / (y[:, 3].std(ddof=1) / np.sqrt(H)), bi / (d.std(ddof=1) / np.sqrt(H))))
    return np.mean(ratios, 0).round(3).tolist()


def main(nsim=2000, seed=20261211):
    rng = np.random.default_rng(seed)
    out = dict(model=__doc__.split("\n\n")[1], bootstrap_se_ratio_cell_and_I=bootstrap_check(), runs=[])
    for H in (216, 288):
        for sigma, label in ((0.5, "mild"), (1.5, "moderate"), (5.0, "near-deterministic")):
            for rho in (0.0, .5, .9):
                for sigma_w in (0.0, .3):
                    base = dict(H=H, sigma=sigma, regime=label, rho=rho, sigma_w=sigma_w)
                    res = {}
                    res["null"] = scenario(H, [0, 0, 0, 0], sigma, rho, sigma_w, nsim, rng)
                    for d in (.05, .10, .15):
                        res[f"all_{d}"] = scenario(H, [d] * 4, sigma, rho, sigma_w, nsim, rng)
                        res[f"RA_only_{d}"] = scenario(H, [0, 0, 0, d], sigma, rho, sigma_w, nsim, rng)
                    out["runs"].append({**base, **res})
    (ROOT / "design" / "c2_power.json").write_text(json.dumps(out, indent=1))
    return out


def summary(out):
    print("bootstrap/normal SE ratio (cell, I):", out["bootstrap_se_ratio_cell_and_I"])
    print("H  regime              rho  sw  | FWER  eqv-joint | det .05 .10 .15 (all cells) | I det .10 .15 (RA only) | false-eqv at .10 .15")
    for r in out["runs"]:
        n = r["null"]
        line = (f"{r['H']} {r['regime']:<19} {r['rho']:.1f} {r['sigma_w']:.1f} | {1 - np.prod([1 - x for x in n['reject']]):.3f}"
                f"*  {n['joint_equivalence']:.2f}     | "
                + " ".join(f"{r[f'all_{d}']['reject'][0]:.2f}" for d in (.05, .10, .15))
                + " | " + " ".join(f"{r[f'RA_only_{d}']['reject'][4]:.2f}" for d in (.10, .15))
                + " | " + " ".join(f"{r[f'all_{d}']['equivalent'][0]:.3f}" for d in (.10, .15)))
        print(line)
    print("* FWER column is an upper approximation from marginal rejection rates.")


if __name__ == "__main__":
    summary(main())
