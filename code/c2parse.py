"""C2 strict parsers (draft r2, 2026-12-10). Not frozen.

choice:    smparse.strict_choice (C1's validated parser). Distinct repeated CHOICE lines are
           rejected (multiple_choice). Identical repeats are accepted.
forecast:  one FORECAST line (distinct repeats rejected), every displayed label exactly once,
           whole or decimal numbers from 0 to 100.
number:    one FINAL line holding a number (comprehension items only).
"""
from __future__ import annotations
import re

import smparse

_FC_LINE = re.compile(r"^\s*\**\s*FORECAST\s*=\s*(.*?)\s*\**\s*$", re.IGNORECASE)
_FIN_LINE = re.compile(r"^\s*\**\s*FINAL\s*=\s*(.*?)\s*\**\s*$", re.IGNORECASE)
_ITEM = re.compile(r"^\s*([A-Za-z]{2})\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%?\s*$")


def choice(text: str, eligible: list[str]):
    return smparse.strict_choice(text, eligible)


def forecast(text: str, labels: list[str]):
    lines = [m.group(1) for m in (_FC_LINE.match(l) for l in text.splitlines()) if m]
    if not lines:
        return None, "no_forecast"
    if len(set(lines)) > 1:
        return None, "multiple_forecast"
    out = {}
    for item in lines[-1].rstrip(".").split(","):
        m = _ITEM.match(item)
        if not m:
            return None, "malformed"
        lab = m.group(1).upper()
        if lab in out:
            return None, "duplicate_label"
        out[lab] = float(m.group(2))
    if set(out) != set(labels):
        return None, "wrong_labels"
    if any(not 0 <= v <= 100 for v in out.values()):
        return None, "out_of_range"
    return out, "ok"


def number(text: str):
    lines = [m.group(1) for m in (_FIN_LINE.match(l) for l in text.splitlines()) if m]
    if not lines:
        return None, "no_final"
    if len(set(lines)) > 1:
        return None, "multiple_final"
    raw = lines[-1].rstrip(".").rstrip("%")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", raw):
        return None, "malformed"
    return float(raw), "ok"


def parse(entry: dict, text: str):
    k = entry["response_type"]
    if k == "choice":
        return choice(text, entry["candidates"])
    if k == "forecast":
        return forecast(text, entry["candidates"])
    if k == "number":
        return number(text)
    raise ValueError(k)


SELFTEST = [
    ("choice", "I pick KZ.\nCHOICE=KZ", ["KZ", "BQ"], "KZ", "ok"),
    ("choice", "CHOICE=kz", ["KZ", "BQ"], "KZ", "ok"),
    ("choice", "CHOICE=KZ\nCHOICE=BQ", ["KZ", "BQ"], None, "multiple_choice"),
    ("choice", "CHOICE=KZ\nCHOICE=KZ", ["KZ", "BQ"], "KZ", "ok"),
    ("choice", "CHOICE=XX", ["KZ", "BQ"], None, "ineligible"),
    ("choice", "KZ", ["KZ", "BQ"], None, "no_choice"),
    ("forecast", "FORECAST=KZ:75,BQ:70", ["KZ", "BQ"], {"KZ": 75.0, "BQ": 70.0}, "ok"),
    ("forecast", "**FORECAST=KZ: 75%, BQ: 72.5**", ["KZ", "BQ"], {"KZ": 75.0, "BQ": 72.5}, "ok"),
    ("forecast", "FORECAST=KZ:75,KZ:70", ["KZ", "BQ"], None, "duplicate_label"),
    ("forecast", "FORECAST=KZ:75", ["KZ", "BQ"], None, "wrong_labels"),
    ("forecast", "FORECAST=KZ:175,BQ:70", ["KZ", "BQ"], None, "out_of_range"),
    ("forecast", "FORECAST=KZ:75,BQ:70\nFORECAST=KZ:70,BQ:75", ["KZ", "BQ"], None, "multiple_forecast"),
    ("forecast", "FORECAST=KZ:about 75,BQ:70", ["KZ", "BQ"], None, "malformed"),
    ("number", "FINAL=75", None, 75.0, "ok"),
    ("number", "FINAL=75\nFINAL=70", None, None, "multiple_final"),
]


def selftest() -> list[str]:
    fails = []
    for kind, txt, labs, val, st in SELFTEST:
        e = {"response_type": kind, "candidates": labs}
        v, s = parse(e, txt)
        if (v, s) != (val, st):
            fails.append(f"{kind} {txt!r}: got {(v, s)}, expected {(val, st)}")
    return fails
