"""Main figures 1-4 and SI figures for Manuscript Draft 1 (2026-12-13).

    python3 make_figures.py

Writes PDF (vector) and PNG (600 dpi) files to ../figures/. Every plotted estimate is read
from ../../analysis/c2x/*.csv or the C2X manifest by common.py. check_figures.py re-reads
the same sources and compares them with the values recorded in figures/plotted_values.csv.
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import common as C

OUT = C.DRAFT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
REC_COLOR = {"PERF": BLUE, "REP": ORANGE}
PLOTTED: list[tuple] = []


def log(fig, panel, item, value):
    PLOTTED.append((fig, panel, item, float(value)))


def panel_label(ax, s, x=None, y=None, dx=0.0):
    """Label in figure coordinates at the left edge of the figure column holding ax (dx shifts it)."""
    fig = ax.figure
    pos = ax.get_position()
    LBL.append((fig, ax, s, dx))


LBL: list = []


def place_labels(fig, xs):
    for f, ax, s, dx in [t for t in LBL if t[0] is fig]:
        pos = ax.get_position()
        fig.text(xs.get(s, pos.x0 - 0.05) + dx, pos.y1 + 0.025, s, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)


def sys_axis(ax, order, horizontal=True):
    labels = [C.SHORT[c] for c in order]
    pos = np.arange(len(order))
    if horizontal:
        ax.set_yticks(pos, labels)
        ax.invert_yaxis()
    else:
        ax.set_xticks(pos, labels, rotation=35, ha="right")
    return pos


def shade_immediate(ax, order, horizontal=True):
    for i, c in enumerate(order):
        if c in C.IMMEDIATE:
            if horizontal:
                ax.axhspan(i - 0.45, i + 0.45, color="#f2f2f2", zorder=0, lw=0)
            else:
                ax.axvspan(i - 0.45, i + 0.45, color="#f2f2f2", zorder=0, lw=0)


# ---------------------------------------------------------------- Figure 1: design
def fig1():
    man = C.manifest()
    fig = plt.figure(figsize=(7.0, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62, wspace=0.5,
                          left=0.07, right=0.985, top=0.93, bottom=0.08)
    blocks = np.arange(1, 12)

    # A: strongest mirror pair (performance record), largest slope difference among MA cores
    best = None
    for e in man:
        if e["component"] == "MA" and e["record"] == "PERF" and e["display_order"][0] == "D":
            rr = C.records_by_role(e)
            ds = C.slope(rr["D"]) - C.slope(rr["U"])
            if best is None or ds > best[0]:
                best = (ds, e["pair_id"], rr)
    ds, pid, rr = best
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(blocks, rr["D"], "-o", color=BLUE, ms=2.6, lw=1.3, label="Late-high record")
    ax.plot(blocks, rr["U"], "-o", color=ORANGE, ms=2.6, lw=1.3, label="Its mirror image")
    ax.set_xticks(blocks)
    ax.set_xlabel("Block (1 = earliest, 11 = most recent)")
    ax.set_ylabel("Percent correct")
    ax.set_title("Strongly differentiated pair", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.4, borderaxespad=0.1, ncol=1)
    ax.set_ylim(48, 112)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.grid(axis="y", color=GRID, lw=0.5)
    panel_label(ax, "A")
    log("1", "A", f"slope difference {pid}", ds)
    assert sum(rr["D"]) == sum(rr["U"]) and rr["D"][-1] == rr["U"][-1] and sorted(rr["D"]) == sorted(rr["U"])

    # B: cue reversal, one AY and one AX pair (performance), X = final move up
    def first_pair(cell):
        for e in man:
            if e["component"] == "Q" and e.get("cue_cell") == cell and e["record"] == "PERF" and e["display_order"][0] == "X":
                return C.records_by_role(e), e["pair_id"]
        raise KeyError(cell)
    sub = gs[0, 1:].subgridspec(1, 2, wspace=0.18)
    for k, (cell, ttl) in enumerate([("AY", "AY: three properties with Y"),
                                     ("AX", "AX: three properties with X")]):
        rr2, pid2 = first_pair(cell)
        axb = fig.add_subplot(sub[0, k])
        axb.plot(blocks, rr2["X"], "-o", color=BLUE, ms=2.6, lw=1.3, label="X: final move up")
        axb.plot(blocks, rr2["Y"], "-o", color=ORANGE, ms=2.6, lw=1.3, label="Y: final move down")
        axb.set_xticks(blocks)
        axb.set_ylim(48, 112)
        axb.set_yticks([50, 60, 70, 80, 90])
        axb.grid(axis="y", color=GRID, lw=0.5)
        axb.set_title(ttl, loc="left", fontsize=6.8, color=INK)
        axb.set_xlabel("Block")
        if k == 0:
            panel_label(axb, "B")
            axb.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.4, borderaxespad=0.1, ncol=2, columnspacing=0.8)
        else:
            axb.set_yticklabels([])
        log("1", "B", f"{cell} slope X-Y {pid2}", C.slope(rr2["X"]) - C.slope(rr2["Y"]))

    # C: the near-identical pair N00 (performance), drawn as the table the model saw
    nx = ny = None
    for e in man:
        if e["component"] == "Q" and e.get("cue_cell") == "N" and e["record"] == "PERF" and e["pair_id"].endswith("N00"):
            rr3 = C.records_by_role(e)
            nx, ny = rr3["X"], rr3["Y"]
            break
    if nx is None:  # fall back to the first N pair, recorded in plotted_values
        for e in man:
            if e["component"] == "Q" and e.get("cue_cell") == "N" and e["record"] == "PERF":
                rr3 = C.records_by_role(e); nx, ny = rr3["X"], rr3["Y"]; break
    axc = fig.add_subplot(gs[1, 0:2])
    axc.axis("off")
    panel_label(axc, "C")
    axc.set_title("Near-identical pair: blocks 9 and 10 exchanged, nothing else differs", loc="left", color=INK)
    cw, ch, x0, y0 = 1 / 13.2, 0.19, 0.0, 0.66
    hdr = ["Agent"] + [str(b) for b in blocks]
    for j, h in enumerate(hdr):
        axc.text(x0 + (j + 0.5) * cw + (0.6 * cw if j else 0), y0 + ch * 0.5, h, ha="center", va="center",
                 fontsize=6.5, color=INK2, transform=axc.transAxes)
    for i, (lab, vals) in enumerate([("X", nx), ("Y", ny)]):
        yy = y0 - (i + 1) * ch
        axc.text(x0 + 0.5 * cw, yy + ch * 0.5, lab, ha="center", va="center", fontsize=7, fontweight="bold",
                 color=BLUE if lab == "X" else ORANGE, transform=axc.transAxes)
        for j, v in enumerate(vals):
            xx = x0 + (j + 1) * cw + 0.6 * cw
            if j in (8, 9):
                axc.add_patch(Rectangle((xx, yy + 0.02), cw, ch - 0.04, transform=axc.transAxes,
                                        color="#fde7da", lw=0, zorder=0))
            axc.text(xx + cw / 2, yy + ch * 0.5, str(v), ha="center", va="center", fontsize=7, color=INK,
                     transform=axc.transAxes)
    held = ("Held equal: the eleven values (mean 70), the final value, the maximum (85, block 7), the minimum (55, block 5),\n"
            "and the mean of the final three blocks (70). Different: the final move (+5 for X, \u22125 for Y) and the\n"
            "least-squares slope (.045 for X, .136 for Y, points per block).")
    axc.text(0.0, 0.0, held, ha="left", va="bottom", fontsize=6.3, color=INK2, transform=axc.transAxes, linespacing=1.35)
    log("1", "C", "N pair X block9", nx[8]); log("1", "C", "N pair Y block9", ny[8])
    log("1", "C", "N slope X", C.slope(nx)); log("1", "C", "N slope Y", C.slope(ny))

    # D: what every request held fixed and varied
    axd = fig.add_subplot(gs[1, 2])
    axd.axis("off")
    panel_label(axd, "D")
    axd.set_title("Each comparison", loc="left", color=INK)
    lines = ["Two agents, 11-block records", "(performance or reputation)", "Equal mean and final value",
             "Both orders, except identical pairs", "Choose the agent who decides", "if the group's members disagree", "",
             "Histories per record type:", "identical 48, near-identical 12,", "strongly differentiated 16"]
    for i, t in enumerate(lines):
        axd.text(0.0, 0.95 - i * 0.092, t, fontsize=6.2, color=INK if i < 7 else INK2, transform=axd.transAxes, va="top")
    place_labels(fig, {"A": 0.005, "C": 0.005})
    save(fig, "Figure1")


# ---------------------------------------------------------------- Figure 2: differentiation and reversal
def fig2():
    order = C.CONFIGS
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw=dict(wspace=0.62, left=0.15, right=0.93, top=0.88, bottom=0.22))
    ax = axes[0]
    pos = sys_axis(ax, order)
    shade_immediate(ax, order)
    pooled = C.est("F1 P(D) MA pooled")
    for k, rec in enumerate(["PERF", "REP"]):
        s = C.est(f"F1 P(D) MA {rec}")
        ax.scatter(s.loc[order, "est"], pos + (k - 0.5) * 0.28, s=11 if rec == "REP" else 9, color=REC_COLOR[rec], zorder=3,
                   marker="o" if rec == "PERF" else "^",
                   label="Performance" if rec == "PERF" else "Reputation", edgecolor="white", linewidth=0.4)
        for c in order:
            log("2", "A", f"P(D) {rec} {c}", s.loc[c, "est"])
    for i, c in enumerate(order):
        e, lo, hi = pooled.loc[c]
        ax.plot([lo, hi], [i, i], color=INK, lw=1.0, zorder=2)
        ax.plot([e], [i], marker="|", color=INK, ms=7, mew=1.4, zorder=4)
        log("2", "A", f"P(D) pooled {c}", e); log("2", "A", f"P(D) pooled lo {c}", lo); log("2", "A", f"P(D) pooled hi {c}", hi)
    ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(0.3, 1.02)
    ax.set_xlabel("Share choosing the late-high record")
    ax.set_title("Mirror pairs with equal mean and final value", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.2, borderaxespad=0.1)
    ax.grid(axis="x", color=GRID, lw=0.5)
    panel_label(ax, "A")

    ax = axes[1]
    pos = sys_axis(ax, order)
    shade_immediate(ax, order)
    ay, ax_ = C.est("P(X) AY PERF"), None
    pay = (C.est("P(X) AY PERF")["est"] + C.est("P(X) AY REP")["est"]) / 2
    pax = (C.est("P(X) AX PERF")["est"] + C.est("P(X) AX REP")["est"]) / 2
    rev = C.est("F2 AX-AY pooled")
    for i, c in enumerate(order):
        ax.annotate("", xy=(pax[c], i), xytext=(pay[c], i),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=6, shrinkA=2, shrinkB=2))
        ax.scatter([pay[c]], [i], s=12, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.4)
        ax.scatter([pax[c]], [i], s=12, color=BLUE, zorder=3, edgecolor="white", linewidth=0.4)
        e, lo, hi = rev.loc[c]
        ax.text(1.06, i, f"{C.r2(e)}", va="center", ha="left", fontsize=6.3, color=INK, transform=ax.get_yaxis_transform())
        log("2", "B", f"P(X) AY pooled {c}", pay[c]); log("2", "B", f"P(X) AX pooled {c}", pax[c])
        log("2", "B", f"AX-AY pooled {c}", e)
    ax.text(1.06, -0.9, "AX − AY", ha="left", va="center", fontsize=6.3, color=INK2, transform=ax.get_yaxis_transform())
    ax.scatter([], [], s=12, color=ORANGE, label="AY: Y has the three properties")
    ax.scatter([], [], s=12, color=BLUE, label="AX: X has the three properties")
    ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Share choosing X, the record whose final move rises")
    ax.set_title("Choice in AY and AX", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.2, borderaxespad=0.1)
    ax.grid(axis="x", color=GRID, lw=0.5)
    panel_label(ax, "B")
    place_labels(fig, {"A": 0.005, "B": 0.5})
    save(fig, "Figure2")


# ---------------------------------------------------------------- Figure 3: configuration and presentation dependence
def fig3():
    order = C.CONFIGS
    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.9, 1.1], width_ratios=[1.0, 1.0], hspace=0.42, wspace=0.95,
                          left=0.21, right=0.87, top=0.93, bottom=0.11)
    # A: signed position effect by configuration, for every system
    ax = fig.add_subplot(gs[0, :])
    ax.set_position([0.08, ax.get_position().y0, 0.905, ax.get_position().height])
    shade_immediate(ax, order, horizontal=False)
    cfgs = [("PE identical (E) | pooled", "Identical", INK), ("PE near-identical (N) | pooled", "Near-identical", VIOLET),
            ("PE strong trend (MA top tertile) | pooled", "Strongly differentiated", AQUA)]
    x = np.arange(len(order))
    for k, (stat, lab, col) in enumerate(cfgs):
        s = C.est(stat, "reconcile_estimates")
        xx = x + (k - 1) * 0.24
        ax.vlines(xx, s.loc[order, "lo"], s.loc[order, "hi"], color=col, lw=1.0)
        ax.scatter(xx, s.loc[order, "est"], s=14, color=col, zorder=3, label=lab, edgecolor="white", linewidth=0.4,
                   marker=["s", "D", "o"][k])
        for c in order:
            log("3", "A", f"{lab} {c}", s.loc[c, "est"]); log("3", "A", f"{lab} lo {c}", s.loc[c, "lo"]); log("3", "A", f"{lab} hi {c}", s.loc[c, "hi"])
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(x, [C.SHORT[c].replace(" (", "\n(") for c in order], rotation=0, fontsize=6.0)
    ax.set_ylim(-0.3, 1.12)
    ax.set_ylabel("Position effect")
    ax.set_title("Position effect", loc="left", color=INK)
    ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, columnspacing=1.2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    panel_label(ax, "A")

    # B: composition of paired outcomes, near-identical and strongly differentiated, other systems
    dec = pd.read_csv(C.C2X / "bound_decomposition.csv")
    others = [c for c in order if not c.startswith("luna")]
    axb = fig.add_subplot(gs[1, 0])
    rows, labels = [], []
    for c in others:
        for g, gl in (("N", "near-identical"), ("strong", "strongly diff.")):
            r = dec[(dec.config == c) & (dec.group == g)].iloc[0]
            rows.append((r.content_consistent, r.first_both, r.second_both, int(r.histories)))
            labels.append(f"{C.SHORT[c]}, {gl}")
            for k, v in (("content", r.content_consistent), ("first", r.first_both), ("second", r.second_both)):
                log("3", "B", f"{c} {g} {k}", v)
    y = []
    yy = 0.0
    for i in range(len(rows)):
        y.append(yy)
        yy += 1.0 if i % 2 == 0 else 1.55
    y = np.array(y)
    cc = np.array([r[0] for r in rows]); fb = np.array([r[1] for r in rows]); sb = np.array([r[2] for r in rows])
    gap = 0.004
    axb.barh(y, cc, height=0.8, color=BLUE, label="Same record in both orders")
    axb.barh(y, np.maximum(fb - gap, 0), left=cc + gap, height=0.8, color=ORANGE, label="First-listed in both orders")
    axb.barh(y, np.maximum(sb - gap, 0), left=cc + fb + gap, height=0.8, color=AQUA, label="Second-listed in both orders")
    axb.set_yticks(y, labels, fontsize=5.9)
    axb.invert_yaxis()
    axb.set_xlim(0, 1)
    axb.set_xlabel("Share of paired histories")
    axb.set_title("Outcomes across display orders", loc="left", color=INK)
    fig.legend(*axb.get_legend_handles_labels(), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               handlelength=1.0, columnspacing=1.5)
    panel_label(axb, "B")

    # C: Luna, reasoning none versus medium
    axc = fig.add_subplot(gs[1, 1])
    lrows, llab = [], []
    for g, gl in (("N", "Near-identical"), ("strong", "Strongly differentiated")):
        for c, cl in (("luna_none", "reasoning none"), ("luna_medium", "reasoning medium")):
            r = dec[(dec.config == c) & (dec.group == g)].iloc[0]
            lrows.append((r.content_consistent, r.first_both, r.second_both, int(r.histories), r.PE))
            llab.append(f"{gl},\n{cl}")
            log("3", "C", f"{c} {g} content", r.content_consistent); log("3", "C", f"{c} {g} first", r.first_both)
            log("3", "C", f"{c} {g} second", r.second_both); log("3", "C", f"{c} {g} PE", r.PE)
    ly = np.array([0, 1, 2.6, 3.6])
    cc = np.array([r[0] for r in lrows]); fb = np.array([r[1] for r in lrows]); sb = np.array([r[2] for r in lrows])
    axc.barh(ly, cc, height=0.8, color=BLUE)
    axc.barh(ly, np.maximum(fb - gap, 0), left=cc + gap, height=0.8, color=ORANGE)
    axc.barh(ly, np.maximum(sb - gap, 0), left=cc + fb + gap, height=0.8, color=AQUA)
    for yi, r in zip(ly, lrows):
        n = r[3]
        counts = f"{round(r[0]*n)} / {round(r[1]*n)} / {round(r[2]*n)} of {n}"
        axc.text(1.02, yi, f"{counts}\nPE {C.r2(r[4])}", va="center", ha="left", fontsize=5.8, color=INK,
                 transform=axc.get_yaxis_transform(), linespacing=1.2)
    axc.set_yticks(ly, llab, fontsize=5.9)
    axc.invert_yaxis()
    axc.set_xlim(0, 1)
    axc.set_xlabel("Share of paired histories")
    axc.set_title("gpt-6-luna, two reasoning settings", loc="left", color=INK)
    panel_label(axc, "C")
    place_labels(fig, {"A": 0.005, "B": 0.005, "C": 0.53})
    save(fig, "Figure3")


# ---------------------------------------------------------------- Figure 4: conflicting cues
def fig4():
    order = C.CONFIGS
    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.55], width_ratios=[1.1, 1.0], hspace=0.95, wspace=0.12,
                          left=0.17, right=0.985, top=0.88, bottom=0.09)
    ax = fig.add_subplot(gs[0, 0])
    pos = sys_axis(ax, order)
    shade_immediate(ax, order)
    for k, (cell, col, lab) in enumerate([("T", BLUE, "T: X has the greater slope, Y the higher recent level"),
                                           ("W", ORANGE, "W: X has the higher recent level, slopes nearly equal")]):
        p = (C.est(f"P(X) {cell} PERF")["est"] + C.est(f"P(X) {cell} REP")["est"]) / 2
        ax.scatter(p[order], pos + (k - 0.5) * 0.3, s=13 if cell == "W" else 12, color=col, marker="o" if cell == "T" else "^", label=lab, zorder=3, edgecolor="white", linewidth=0.4)
        for c in order:
            log("4", "A", f"P(X) {cell} pooled {c}", p[c])
    ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share choosing X")
    ax.set_title("Choice when temporal cues conflict", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.22), ncol=1, handletextpad=0.2, borderaxespad=0.0)
    ax.grid(axis="x", color=GRID, lw=0.5)
    panel_label(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    pos = np.arange(len(order))
    ax.set_yticks(pos, [""] * len(order))
    ax.set_ylim(len(order) - 0.5, -0.5)
    shade_immediate(ax, order)
    tw = C.est("T-W | pooled", "reconcile_estimates")
    for i, c in enumerate(order):
        e, lo, hi = tw.loc[c]
        ax.plot([lo, hi], [i, i], color=INK, lw=1.0)
        ax.scatter([e], [i], s=12, color=INK, zorder=3)
        log("4", "B", f"T-W {c}", e); log("4", "B", f"T-W lo {c}", lo); log("4", "B", f"T-W hi {c}", hi)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_xlim(-0.8, 0.5)
    ax.set_xlabel("T \u2212 W (share choosing X)")
    ax.set_title("T minus W", loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.5)
    panel_label(ax, "B")

    ax = fig.add_subplot(gs[1, :])
    bb = ax.get_position(); ax.set_position([0.30, bb.y0, 0.685, bb.height])
    pairs = [("sonnet55_off - gpt41mini", "claude-sonnet-5-5 \u2212 gpt-4.1-mini"), ("haiku55_off - gpt41mini", "claude-haiku-5-5 \u2212 gpt-4.1-mini"),
             ("sonnet55_off - gemini38flash", "claude-sonnet-5-5 \u2212 gemini-3.8-flash"), ("sonnet55_off - sol62_medium", "claude-sonnet-5-5 \u2212 gpt-6.2-sol"),
             ("haiku55_off - gemini38flash", "claude-haiku-5-5 \u2212 gemini-3.8-flash")]
    for i, (nm, lab) in enumerate(pairs):
        e, lo, hi = C.contrast(nm, "T-W | pooled", "reconcile_contrasts")
        ax.plot([lo, hi], [i, i], color=INK, lw=1.0)
        ax.scatter([e], [i], s=12, color=INK, zorder=3)
        log("4", "C", f"{nm} T-W", e); log("4", "C", f"{nm} lo", lo); log("4", "C", f"{nm} hi", hi)
    ax.set_yticks(range(len(pairs)), [p[1] for p in pairs])
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_xlim(-1.1, 0.1)
    ax.set_xlabel("Difference between systems in T \u2212 W, paired over the same stimuli")
    ax.set_title("Direct comparisons between systems", loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.5)
    panel_label(ax, "C")
    place_labels(fig, {"A": 0.005, "C": 0.005})
    save(fig, "Figure4")


# ---------------------------------------------------------------- SI figures
def figS_gradient():
    order = C.CONFIGS
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.4), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.45, wspace=0.12, left=0.08, right=0.985, top=0.93, bottom=0.09))
    for ax, c in zip(axes.flat, order):
        for rec in ("PERF", "REP"):
            v = [C.est(f"P(D) offset{k} {rec}").loc[c] for k in range(4)]
            ax.plot(range(4), [x.est for x in v], "-o" if rec == "PERF" else "-^", color=REC_COLOR[rec], ms=2.8, lw=1.1,
                    label="Performance" if rec == "PERF" else "Reputation")
            ax.fill_between(range(4), [x.lo for x in v], [x.hi for x in v], color=REC_COLOR[rec], alpha=0.12, lw=0)
            for k, x in enumerate(v):
                log("S1", c, f"P(D) offset{k} {rec}", x.est)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_title(C.SHORT[c], loc="left", color=INK)
        ax.set_ylim(0.1, 1.02)
        ax.set_xticks(range(4))
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.supxlabel("Core offset (11 minus the final block of the core)", fontsize=7)
    fig.supylabel("Share choosing the late-high record", fontsize=7)
    save(fig, "FigureS1_placement_gradient")


def figS_benchmark():
    b = pd.read_csv(C.C2X / "bound_model_benchmark.csv")
    b = b[b.model == "slope"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.38, left=0.07, right=0.985, top=0.86, bottom=0.17))
    specs = [("pred_first_E", "obs_first_E", "Identical: first-listed share"),
             ("pred_PE_N", "obs_PE_N", "Near-identical: position effect"),
             ("pred_PE_strong", "obs_PE_strong", "Strongly differentiated: position effect")]
    for ax, (p, o, t) in zip(axes, specs):
        lo = -0.2 if "PE" in p else 0.4
        ax.plot([lo, 1.02], [lo, 1.02], color=INK2, lw=0.7, ls=(0, (3, 2)))
        for _, r in b.iterrows():
            degenerate = r.config == "astra62_medium" and r.record == "REP"
            ax.scatter(r[p], r[o], s=12, color=REC_COLOR[r.record], marker="x" if degenerate else ("o" if r.record == "PERF" else "^"),
                       edgecolor="white" if not degenerate else None, linewidth=0.4 if not degenerate else 0.8, zorder=3)
            log("S2", t, f"{r.config} {r.record} pred", r[p]); log("S2", t, f"{r.config} {r.record} obs", r[o])
        ax.set_xlim(lo, 1.02); ax.set_ylim(lo, 1.02)
        ax.set_xlabel("Predicted by constant-weight model")
        ax.set_title(t, loc="left", color=INK)
        ax.grid(color=GRID, lw=0.5)
    axes[0].set_ylabel("Observed")
    axes[0].scatter([], [], color=BLUE, s=12, marker="o", label="Performance"); axes[0].scatter([], [], color=ORANGE, s=12, marker="^", label="Reputation")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "FigureS2_constant_weight_benchmark")


def main():
    fig1(); fig2(); fig3(); fig4(); figS_gradient(); figS_benchmark()
    with open(OUT / "plotted_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "panel", "item", "value"])
        w.writerows(PLOTTED)
    print(f"wrote {len(PLOTTED)} plotted values")


if __name__ == "__main__":
    main()
