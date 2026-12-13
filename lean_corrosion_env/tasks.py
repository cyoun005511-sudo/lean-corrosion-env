"""Splits, task items and prompts. No dependency on any RL framework. Rewards: see reward.py.

Task "predict"  (a): given a molecule and the conditions of ONE source, predict the measured IE (%).
Task "compare"  (b): given two molecules measured by the SAME source under the SAME conditions,
                     say which one protects better. Pairs closer than the source noise are excluded.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .data import SOURCES
from .reward import IE_MAX, IE_MIN, SYSTEM_PROMPT, score  # noqa: F401  (re-exported)

SPLITS = ("train", "dev", "test")
SPLIT_FRACTIONS = (0.60, 0.10, 0.30)   # big test: the sources are small
PUBLIC_SALT = "lean-corrosion-v2"


def assign_split(scaffold: str, salt: str = PUBLIC_SALT) -> str:
    """Deterministic split by scaffold hash: the same scaffold is in the same split in every source."""
    h = int(hashlib.sha256((salt + "|" + scaffold).encode()).hexdigest()[:12], 16) / 16**12
    if h < SPLIT_FRACTIONS[0]:
        return "train"
    return "dev" if h < SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1] else "test"


def add_splits(d: pd.DataFrame, salt: str = PUBLIC_SALT) -> pd.DataFrame:
    d = d.copy()
    d["split"] = d["scaffold"].map(lambda s: assign_split(s, salt))
    return d


# ---------------------------------------------------------------- items

@dataclass
class Item:
    id: str
    task: str                 # "predict" | "compare"
    source: str
    split: str
    prompt: str
    answer: str               # canonical answer: number as text, or "A"/"B"
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _conditions(source: str, pH) -> str:
    s = SOURCES[source]
    lines = [f"- Laboratory: {s.lab}", f"- Method: {s.method}", f"- Alloy: {s.alloy}",
             f"- Electrolyte: {s.electrolyte}", f"- Exposure time: {s.duration_h:g} h"]
    if s.conc_mM is not None:
        lines.append(f"- Inhibitor concentration: {s.conc_mM:g} mM")
    if pH is not None and not (isinstance(pH, float) and math.isnan(pH)):
        lines.append(f"- pH: {pH:g}")
    return "\n".join(lines)


def predict_prompt(source: str, smiles: str, pH) -> str:
    return (
        f"Conditions:\n{_conditions(source, pH)}\n\nMolecule (SMILES): {smiles}\n\n"
        "Predict the inhibition efficiency IE in % measured under these conditions "
        "(IE = 100 x (1 - corrosion rate with inhibitor / corrosion rate without)). "
        "IE can be negative if the molecule accelerates corrosion. "
        f"Give one number between {IE_MIN:g} and {IE_MAX:g}, e.g. <answer>42</answer>."
    )


def compare_prompt(source: str, smiles_a: str, smiles_b: str, pH) -> str:
    return (
        f"Conditions (same for both molecules):\n{_conditions(source, pH)}\n\n"
        f"Molecule A (SMILES): {smiles_a}\nMolecule B (SMILES): {smiles_b}\n\n"
        "Which molecule gives the higher inhibition efficiency under these conditions? "
        "Answer <answer>A</answer> or <answer>B</answer>."
    )


def _item_id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def deadzone_loss(x, y, tol):
    return np.maximum(np.abs(np.asarray(x, float) - np.asarray(y, float)) - tol, 0.0)


def best_constants(d: pd.DataFrame) -> dict[str, float]:
    """Per source, the constant (0.5-point grid) that minimises the mean dead-zone loss on the train split."""
    tr = d[d["split"] == "train"]
    grid = np.arange(IE_MIN, IE_MAX + 0.25, 0.5)
    out = {}
    for s in d["source"].unique():
        y = tr[tr["source"] == s]["ie"].to_numpy()
        tol = SOURCES[s].noise_sd
        losses = [deadzone_loss(c, y, tol).mean() for c in grid]
        out[s] = float(grid[int(np.argmin(losses))])
    return out


# Winkler 2016 is left out of "predict": its IE spread (SD 21 points) is below the assumed noise (25),
# so even a perfect answer barely beats the constant (oracle reward ~0.1). It stays in "compare".
PREDICT_SOURCES = ("ozkan2024", "harvey2011")


def predict_items(d: pd.DataFrame) -> list[Item]:
    med = best_constants(d)
    out = []
    for r in d[d["source"].isin(PREDICT_SOURCES)].itertuples(index=False):
        pH = None if pd.isna(r.pH) else float(r.pH)
        out.append(Item(
            id=_item_id("predict", r.source, r.parent_smiles, pH), task="predict", source=r.source, split=r.split,
            prompt=predict_prompt(r.source, r.parent_smiles, pH), answer=f"{r.ie:.1f}",
            info={"smiles": r.parent_smiles, "name": r.name, "pH": pH, "ie": float(r.ie),
                  "ie_raw": float(r.ie_raw), "baseline": med[r.source], "tolerance": SOURCES[r.source].noise_sd,
                  "scaffold": r.scaffold}))
    return out


def compare_items(d: pd.DataFrame, max_pairs_per_group: int | None = 400, seed: int = 0) -> list[Item]:
    """Pairs inside one (source, split, pH) group, |delta IE| > noise SD, balanced A/B order."""
    rng = np.random.default_rng(seed)
    out = []
    keys = ["source", "split", "pH"]
    offsets: dict = {}
    for (source, split, pH), g in d.groupby(keys, dropna=False):
        tol = SOURCES[source].noise_sd
        rows = list(g.itertuples(index=False))
        pairs = [(a, b) for i, a in enumerate(rows) for b in rows[i + 1:]
                 if abs(a.ie - b.ie) > tol]
        if max_pairs_per_group and len(pairs) > max_pairs_per_group:
            idx = rng.choice(len(pairs), max_pairs_per_group, replace=False)
            pairs = [pairs[i] for i in sorted(idx)]
        # Balanced order: alternate which molecule is the better one, then shuffle.
        off = offsets.get((source, split), 0)   # parity carried across pH groups of one (source, split)
        offsets[(source, split)] = off + len(pairs)
        order = np.array([(i + off) % 2 for i in range(len(pairs))])
        rng.shuffle(order)
        pH_ = None if pd.isna(pH) else float(pH)
        for (a, b), flip in zip(pairs, order):
            best, worst = (a, b) if a.ie > b.ie else (b, a)
            x, y = (best, worst) if flip == 0 else (worst, best)
            out.append(Item(
                id=_item_id("compare", source, x.parent_smiles, y.parent_smiles, pH_), task="compare",
                source=source, split=split, prompt=compare_prompt(source, x.parent_smiles, y.parent_smiles, pH_),
                answer="A" if flip == 0 else "B",
                info={"smiles_a": x.parent_smiles, "smiles_b": y.parent_smiles, "ie_a": float(x.ie),
                      "ie_b": float(y.ie), "pH": pH_, "tolerance": tol}))
    return out
