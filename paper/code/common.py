"""Shared readers for the manuscript figures and tables (Manuscript Draft 1, 2026-12-13).

Every value is read from the validated analysis outputs in ../../analysis/ and the C2X
manifest. Nothing is recomputed here except arithmetic on those outputs (counts from
shares, rounding). Rounding is half away from zero, to two decimals, everywhere.
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
PROJ = DRAFT.parent
A = PROJ / "analysis"
C2X = A / "c2x"
MAN = PROJ / "design" / "c2x_manifest.jsonl"

CONFIGS = ["gpt41mini", "qwen25_7b", "luna_none", "luna_medium", "sol62_medium",
           "astra62_medium", "haiku55_off", "sonnet55_off", "gemini38flash"]
LABEL = {
    "gpt41mini": "gpt-4.1-mini",
    "qwen25_7b": "Qwen2.5 7B",
    "luna_none": "GPT-6 Luna, reasoning none",
    "luna_medium": "GPT-6 Luna, reasoning medium",
    "sol62_medium": "GPT-6.2 Sol",
    "astra62_medium": "GPT-6.2 Astra",
    "haiku55_off": "Claude Haiku 5.5",
    "sonnet55_off": "Claude Sonnet 5.5",
    "gemini38flash": "Gemini 3.8 Flash",
}
SHORT = {
    "gpt41mini": "gpt-4.1-mini",
    "qwen25_7b": "qwen2.5:7b",
    "luna_none": "gpt-6-luna (none)",
    "luna_medium": "gpt-6-luna (medium)",
    "sol62_medium": "gpt-6.2-sol",
    "astra62_medium": "gpt-6.2-astra",
    "haiku55_off": "claude-haiku-5-5",
    "sonnet55_off": "claude-sonnet-5-5",
    "gemini38flash": "gemini-3.8-flash",
}
# Configurations that generally returned an immediate selection (pilot and main-run token counts).
IMMEDIATE = {"qwen25_7b", "luna_none"}


def r2(x: float) -> str:
    """Two decimals, half away from zero, leading zero dropped, true minus sign."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    # Round away float noise first (e.g. -0.37499999999 stored for an exact -3/8), then half up.
    d = Decimal(repr(round(float(x), 9))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    s = f"{d:.2f}"
    if s in ("-0.00", "0.00"):
        return ".00"
    neg = s.startswith("-")
    s = s.lstrip("-")
    if s.startswith("0."):
        s = s[1:]
    return ("−" if neg else "") + s


def rnum(x: float) -> float:
    return float(Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def est(stat: str, src: str = "estimates") -> pd.DataFrame:
    df = pd.read_csv(C2X / f"{src}.csv")
    key = "config" if "config" in df.columns else "contrast"
    out = df[df.stat == stat].set_index(key)[["est", "lo", "hi"]]
    if out.empty:
        raise KeyError(f"{stat} not in {src}")
    return out


def contrast(name: str, stat: str, src: str = "contrasts") -> tuple[float, float, float]:
    df = pd.read_csv(C2X / f"{src}.csv")
    row = df[(df.contrast == name) & (df.stat == stat)]
    if len(row) != 1:
        raise KeyError(f"{name} / {stat} not unique in {src}")
    r = row.iloc[0]
    return float(r.est), float(r.lo), float(r.hi)


def ci(t) -> str:
    e, lo, hi = t
    return f"{r2(e)} ({r2(lo)} to {r2(hi)})"


def manifest() -> list[dict]:
    return [json.loads(l) for l in open(MAN)]


def table_of(entry: dict) -> dict[str, list[int]]:
    rows = {}
    for line in entry["request"]["messages"][-1]["content"].splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 12 and parts[0] != "Agent":
            rows[parts[0]] = [int(v) for v in parts[1:]]
    return rows


def records_by_role(entry: dict) -> dict[str, list[int]]:
    tb = table_of(entry)
    return {role: tb[lab] for lab, role in entry["roles"].items()}


def slope(v) -> float:
    return float(np.polyfit(np.arange(11), v, 1)[0])
