# Archived: Winkler 2016 optical-rating tasks

**Status:** removed from the environment on 13 Dec 2026. Not loaded by `CorrosionTaskset`.

**Why.** The source is the CSIRO high-throughput optical screen (Winkler et al., *Corros. Sci.* 106 (2016) 229-235; values via DATACORTECH, CC BY 4.0, see `../../LICENSES.md`): AA2024 in 0.1 M NaCl, 24 h, pH 4 and 10, IE rated in steps of 10 points.

1. `predict` was never built on it: the IE spread (SD 21 points) is below the assumed measurement noise (25 points), so even a perfect answer barely beats a constant (oracle reward about +0.1).
2. `compare` was built but is not learnable across scaffolds: a random forest on Morgan fingerprints scored **+0.02** on the test pairs (chance = 0), against +0.29 on dev and +1.00 in-sample (last table before removal, commit `f0e418c`, `env/BASELINES.md`).
3. Optical ratings agree poorly with electrochemistry (Spearman ρ = 0.29 against LPR on shared molecules, `../../../docs/donnees-comparables.md`), and the project dropped the optical stage in v2 (`../../../docs/decisions-v2.md`).

**What is here.** `compare_train.jsonl` and `compare_dev.jsonl`, same format as the active tasks. The test items are deliberately not written: they would reveal which scaffolds belong to the hidden test split shared by all sources. Rebuild with `python -m lean_corrosion_env.archive` (from `env/`).
