# Data licences

Every measurement shipped in `lean_corrosion_env/items/` comes from a source whose licence allows redistribution.
Checked on 13 Dec 2026. Code in this folder: MIT (see `LICENSE`). Task files: CC BY 4.0, with attribution to the sources below.

## Kept

| Source in tasks | What | Where it comes from | Licence | Check |
|---|---|---|---|---|
| `ozkan2024` | IE from LPR averaged over 24 h, AA2024-T3, 0.1 M NaCl, ~3 replicates per molecule | Özkan et al., *npj Mater. Degrad.* (2024), Supplementary Data 1. https://doi.org/10.1038/s41529-024-00435-z | CC BY 4.0 | Open-access article; supplementary data under the article licence (see `../data/ozkan2024/README.md`). |
| `winkler2016` (**archived** 13 Dec 2026, only in `archive/`) | IE from an optical rating, AA2024, 0.1 M NaCl, 24 h, pH 4 and 10 | Values from Winkler et al., *Corros. Sci.* 106 (2016) 229-235, as compiled in DATACORTECH (Galvão et al. 2024). https://data.mendeley.com/datasets/wh7m9kyst3/1 | CC BY 4.0 (DATACORTECH dataset) | Licence read from the Mendeley Data record (see `../data/datacortech/README.md`). We take only the numbers, which DATACORTECH publishes under CC BY 4.0; the 2016 article itself is paywalled and is not copied. |
| `harvey2011` | IE from weight loss after 28 days, 1 mM, AA2024-T3 | Harvey et al., *Corros. Sci.* 53 (2011) 2184-2190, as tabulated in Winkler et al., *Green Chem.* 16 (2014) 3349-3357, Table 1. https://doi.org/10.1039/c3gc42540a | CC BY 3.0 (Green Chem. article) | Licence printed on the open-access article (see `../data/harvey2011/README.md`). |

SMILES were resolved through PubChem (public-domain US government data) and standardised with RDKit.

## Excluded

| Source | Why |
|---|---|
| Obot et al., Corrosion-IE-Dataset (Mendeley, CC BY 4.0) | The record is CC BY 4.0, but it is a compilation of CORDATA, ExCorr and Inhibitor1368, whose own licences we have not verified. Doubtful, so excluded. |
| DATACORTECH, all other entries (`datacortech_autres`) | Licence fine (CC BY 4.0), but the entries come from many laboratories and protocols; the environment never mixes laboratories in one task. Could be added later one paper at a time. |
| Harvey 2011 rows as re-entered in DATACORTECH (`harvey2011_via_datacortech`) | Duplicate of `harvey2011`. |

## Attribution text

> Task data derived from: C. Özkan et al., npj Mater. Degrad. (2024), CC BY 4.0; D. A. Winkler et al., Corros. Sci. 106 (2016), via DATACORTECH (Galvão et al. 2024), CC BY 4.0; T. G. Harvey et al., Corros. Sci. 53 (2011), via D. A. Winkler et al., Green Chem. 16 (2014), CC BY 3.0. Values were averaged, clipped to [-100, 100] and paired; see the code for every transformation.
