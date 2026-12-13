"""Build the task datasets from public, redistributable measurements.

Sources kept (see env/LICENSES.md):
- ozkan2024   : Özkan et al. 2024, LPR averaged over 24 h, AA2024-T3, 0.1 M NaCl, ~3 replicates. CC BY 4.0.
- winkler2016 : ARCHIVED, not used in the tasks (see env/archive/). Winkler et al. 2016 high-throughput optical screen, AA2024, 0.1 M NaCl, 24 h, pH 4 and 10,
                as redistributed by DATACORTECH (Galvão et al. 2024). CC BY 4.0.
- harvey2011  : Harvey et al. 2011 weight loss, 28 days, 1 mM, as tabulated in Winkler et al. 2014
                (Green Chem., CC BY 3.0).

Each source is one laboratory and one method: tasks never mix two sources.

Assumptions (written here on purpose):
- Target = inhibition efficiency IE in %, clipped to [-100, 100]. IE < 0 means the molecule accelerates
  corrosion; below -100 the exact value matters little for screening and would dominate the error.
- Özkan replicates are averaged per molecule (the replicate SD, ~25 IE points, is the noise floor).
- Molecules are matched by their RDKit "parent" (largest fragment, neutralised): salt and acid are the same molecule.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from .reward import IE_MAX, IE_MIN

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"

_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()


@dataclass(frozen=True)
class Source:
    key: str
    lab: str
    method: str
    alloy: str
    electrolyte: str
    duration_h: float
    conc_mM: float | None
    noise_sd: float          # IE points; tolerance for the rewards
    noise_note: str
    citation: str


# Noise: only Özkan has replicates. Value from sim/out/ozkan_stats.json (sd_intra_molecule, IE_LPRavg = 25.1).
OZKAN_SD = 25.0
SOURCES = {
    "ozkan2024": Source(
        "ozkan2024", "Helmholtz-Zentrum Hereon (Özkan et al.)", "linear polarisation resistance, averaged over 24 h",
        "AA2024-T3", "0.1 M NaCl", 24.0, 1.0, OZKAN_SD,
        "measured: pooled replicate SD of IE_LPRavg = 25.1 points (sim/out/ozkan_stats.json)",
        "C. Özkan et al., npj Mater. Degrad. 8 (2024), https://doi.org/10.1038/s41529-024-00435-z"),
    "winkler2016": Source(
        "winkler2016", "CSIRO (Winkler et al.)", "optical rating of corrosion after immersion",
        "AA2024", "0.1 M NaCl", 24.0, 1.0, OZKAN_SD,
        "estimation: no replicates published; Özkan replicate SD reused",
        "D. A. Winkler et al., Corros. Sci. 106 (2016) 229-235, "
        "values via DATACORTECH (Galvão et al. 2024), https://data.mendeley.com/datasets/wh7m9kyst3/1"),
    "harvey2011": Source(
        "harvey2011", "CSIRO (Harvey et al.)", "weight loss after 28 days of immersion",
        "AA2024-T3", "NaCl solution (concentration not stated in the table source)", 672.0, 1.0, OZKAN_SD,
        "estimation: no replicates published; Özkan replicate SD reused",
        "T. G. Harvey et al., Corros. Sci. 53 (2011) 2184-2190, tabulated in D. A. Winkler et al., "
        "Green Chem. 16 (2014) 3349, https://doi.org/10.1039/c3gc42540a (CC BY 3.0)"),
}


def parent(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return Chem.MolToSmiles(_uncharger.uncharge(_chooser.choose(m)))


def scaffold_group(smiles: str) -> str:
    """Bemis-Murcko scaffold; acyclic molecules form their own group (else they would all share one)."""
    m = Chem.MolFromSmiles(smiles)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m is not None else ""
    return scaf if scaf else "acyclic:" + smiles


def _clip(x):
    return np.clip(np.asarray(x, dtype=float), IE_MIN, IE_MAX)


def load_ozkan() -> pd.DataFrame:
    raw = pd.read_excel(DATA / "ozkan2024" / "41529_2024_435_MOESM2_ESM.xlsx", sheet_name="data", header=1)
    raw = raw.rename(columns={"Sample Type": "name", "CAS#": "cas"})
    raw = raw[raw["name"].notna() & ~raw["name"].astype(str).str.startswith("Uninhibited")]
    cas = pd.read_csv(DATA / "ozkan2024" / "cas_smiles.csv", dtype=str).set_index("key")["smiles"].to_dict()
    raw["smiles"] = raw["cas"].astype(str).str.strip().map(cas)
    col = "Inhibitor Efficiency - LPRavg"
    g = raw.dropna(subset=[col, "smiles"]).groupby(["name", "smiles"])[col]
    d = g.agg(["mean", "std", "count"]).reset_index()
    return pd.DataFrame({"source": "ozkan2024", "name": d["name"], "smiles": d["smiles"], "pH": np.nan,
                         "ie": _clip(d["mean"]), "ie_raw": d["mean"], "ie_sd": d["std"], "n_rep": d["count"]})


def _from_merged(source_tag: str, key: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / "externes_aa2024_nacl.csv")
    d = d[d["source"] == source_tag]
    d = d.groupby(["parent_smiles", "pH"], dropna=False).agg(
        name=("name", "first"), smiles=("smiles", "first"), ie_raw=("IE", "mean"),
        ie_sd=("IE", "std"), n_rep=("IE", "size")).reset_index()
    return pd.DataFrame({"source": key, "name": d["name"], "smiles": d["smiles"], "pH": d["pH"],
                         "ie": _clip(d["ie_raw"]), "ie_raw": d["ie_raw"], "ie_sd": d["ie_sd"], "n_rep": d["n_rep"]})


# Archived (v2 suite, 13/12/2026): Winkler 2016 optical ratings. Rankings across scaffolds were not learnable
# (random forest +0.02 on the test pairs). Kept only for env/archive/; see env/archive/winkler2016/README.md.
ARCHIVED_SOURCES = ("winkler2016",)


def load_all(include_archived: bool = False) -> pd.DataFrame:
    d = pd.concat([load_ozkan(), _from_merged("harvey2011_masse", "harvey2011")]
                  + ([_from_merged("winkler2016_optique", "winkler2016")] if include_archived else []),
                  ignore_index=True)
    d["parent_smiles"] = d["smiles"].map(parent)
    d = d.dropna(subset=["parent_smiles", "ie"])
    # Same parent measured twice under the same condition in one source (salt vs acid): average.
    d = (d.groupby(["source", "parent_smiles", "pH"], dropna=False)
           .agg(name=("name", "first"), ie=("ie", "mean"), ie_raw=("ie_raw", "mean"),
                ie_sd=("ie_sd", "mean"), n_rep=("n_rep", "sum")).reset_index())
    d["scaffold"] = d["parent_smiles"].map(scaffold_group)
    return d.sort_values(["source", "parent_smiles", "pH"]).reset_index(drop=True)
