"""C2 exploratory analysis, shared data layer (2026-12-11). Post hoc: every analysis built on this
module was designed after the C2 data were seen. Builds a request-level table for the choice arms
with the displayed histories attached, from the verified pipeline table plus the manifest."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import c2analysis as AN
import c2histories as H

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "c2_explore"


def load():
    entries = AN.load_manifest(ROOT / "design" / "c2_manifest.jsonl")
    recs = AN.load_records(sorted((ROOT / "data" / "c2").glob("responses*.jsonl")))
    df = AN.build_table(entries, [r for r in recs if r.get("kind") == "response"])
    E = {e["id"]: e for e in entries}
    pairs = {p["pair_id"]: p for p in H.sample_pairs(20261211)}
    df["core"] = df["pair_id"].map(lambda k: tuple(pairs[k]["core"]) if isinstance(k, str) else None)
    df["first_role"] = df["id"].map(lambda i: E[i]["display_order"][0] if E[i].get("display_order") else None)
    return df, E, pairs
