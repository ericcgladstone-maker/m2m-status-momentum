"""Strict response parsers (v4.1).

strict_final() is ported unchanged in logic from the validated readout parser
in the readout of an earlier project by the same author
(strict_parse, used for the 2,048-token larger-cap replay accepted in the PNAS
Nexus revision). It validates the whole FINAL= value and never falls back to
the last number in the text.

Status codes: ok | no_final | malformed | out_of_range | multiple_final.
strict_choice() applies the same discipline to the consultation response.
"""
from __future__ import annotations
import math
import re

_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_FINAL_LINE = re.compile(r"^\s*\**\s*FINAL\s*=\s*(.*?)\s*\**\s*$", re.IGNORECASE)
_CHOICE_LINE = re.compile(r"^\s*\**\s*CHOICE\s*=\s*(.*?)\s*\**\s*$", re.IGNORECASE)


def strict_final(txt: str):
    lines = [m.group(1) for m in (_FINAL_LINE.match(l) for l in txt.splitlines()) if m]
    if not lines:
        return None, "no_final"
    if len(set(lines)) > 1:
        return None, "multiple_final"
    raw = lines[-1].rstrip(".")
    if not re.fullmatch(_NUM, raw):
        return None, "malformed"
    v = float(raw)
    if math.isnan(v) or not (0.0 <= v <= 1.0):
        return None, "out_of_range"
    return v, "ok"


def strict_choice(txt: str, eligible: list[str]):
    lines = [m.group(1).strip() for m in (_CHOICE_LINE.match(l) for l in txt.splitlines()) if m]
    if not lines:
        return None, "no_choice"
    if len(set(lines)) > 1:
        return None, "multiple_choice"
    v = lines[-1].rstrip(".").upper()
    if v not in eligible:
        return None, "ineligible"
    return v, "ok"


SELFTEST = [
    # (text, expected value or None, expected status)
    ("FINAL=0.7000", 0.7, "ok"),
    ("Reasoning here.\nFINAL=0.9270", 0.927, "ok"),
    ("**FINAL=0.25**", 0.25, "ok"),
    ("FINAL = 0.5.", 0.5, "ok"),
    ("FINAL=1e-6", 1e-6, "ok"),
    ("FINAL=9.5e-1", 0.95, "ok"),
    ("FINAL=0", 0.0, "ok"),
    ("FINAL=1", 1.0, "ok"),
    ("FINAL=1/5", None, "malformed"),
    ("FINAL=70%", None, "malformed"),
    ("FINAL=about 0.7", None, "malformed"),
    ("FINAL=1.2", None, "out_of_range"),
    ("FINAL=-0.1", None, "out_of_range"),
    ("x 0.79/0.21=3.76", None, "no_final"),
    ("no number", None, "no_final"),
    ("FINAL=0.6\nFINAL=0.7", None, "multiple_final"),
    ("FINAL=0.6\nFINAL=0.6", 0.6, "ok"),
]
CHOICE_SELFTEST = [
    ("CHOICE=P3", ["P2", "P3", "P4", "P5"], "P3", "ok"),
    ("I pick P3.\nCHOICE=p3", ["P2", "P3", "P4", "P5"], "P3", "ok"),
    ("CHOICE=P1", ["P2", "P3", "P4", "P5"], None, "ineligible"),
    ("CHOICE=P2\nCHOICE=P3", ["P2", "P3", "P4", "P5"], None, "multiple_choice"),
    ("P3", ["P2", "P3", "P4", "P5"], None, "no_choice"),
]


def selftest() -> bool:
    ok = True
    for txt, val, st in SELFTEST:
        v, s = strict_final(txt)
        good = s == st and (v == val if val is None else (v is not None and abs(v - val) < 1e-15))
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'} final  {txt!r:32} -> {v!r}, {s}")
    for txt, el, val, st in CHOICE_SELFTEST:
        v, s = strict_choice(txt, el)
        good = (v, s) == (val, st)
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'} choice {txt!r:32} -> {v!r}, {s}")
    return ok


if __name__ == "__main__":
    print("ALL PASS" if selftest() else "FAILURES")


# ---- Relaxed terminal-value extraction (frozen 2026-12-08, sensitivity analysis only) ----
# Accepts FINAL=<number> anywhere in a line (after prose, inside Markdown emphasis, or
# inside LaTeX such as \boxed{FINAL=0.0326}). All FINAL= values in the response must
# agree. The strict status is always retained alongside. Re-asks are never substituted.
_FINAL_ANY = re.compile(r"FINAL\s*=\s*[\*\s]*(" + _NUM + r")")      # uppercase only: prose "final = x" is not a readout


def relaxed_final(txt: str):
    """Strict value when the strict parse succeeds. Otherwise extract uppercase FINAL= values
    anywhere in the text. The rule can add responses but never changes a strict-valid one."""
    v, st = strict_final(txt)
    if st == "ok":
        return v, st
    vals = [m.group(1) for m in _FINAL_ANY.finditer(txt)]
    if not vals:
        return None, "no_final"
    if len({float(v) for v in vals}) > 1:
        return None, "multiple_final"
    v = float(vals[-1])
    if math.isnan(v) or not (0.0 <= v <= 1.0):
        return None, "out_of_range"
    return v, "ok"


RELAXED_SELFTEST = [
    ("Therefore, FINAL=0.5000", 0.5, "ok"),
    ("so **FINAL=0.3000**.", 0.3, "ok"),
    ("$$\\boxed{FINAL=0.0326}$$", 0.0326, "ok"),
    ("FINAL=0.6 then FINAL=0.7", None, "multiple_final"),
    ("FINAL = 1.4", None, "out_of_range"),
    ("probability is 0.7", None, "no_final"),
    ("FINAL=0.7000", 0.7, "ok"),
]
