# Lean corrosion environment

An RL and evaluation environment for chemistry reasoning against **real measurements**: a model reads a molecule (SMILES) and the conditions of a published corrosion experiment, predicts the outcome, and is scored against what the laboratory measured.

## The problem

Corrosion inhibitors are small molecules that slow the corrosion of a metal. Finding good ones is mostly trial and error: public data are scarce, and laboratories disagree with each other because methods, alloys and electrolytes differ. An AI that proposes inhibitors needs a verifier that tells it, honestly, how close it got. This environment is that verifier for existing data. It is a first step: the project's goal is a physical bench that measures new molecules the same way every time.

## Tasks

| Task | Input | Output | Reward |
|---|---|---|---|
| `predict` | one molecule + the conditions of one laboratory | inhibition efficiency IE in %, from -100 to 100 | skill over the best constant answer, with a dead zone equal to the measurement noise |
| `compare` | two molecules measured by the same laboratory under the same conditions | `A` or `B`: which one protects better | +1 correct, -1 wrong |

IE = 100 × (1 − corrosion rate with inhibitor / corrosion rate without). The model may reason, then gives its answer once, inside `<answer>...</answer>`.

**One laboratory per task.** Laboratories agree poorly (Spearman ρ = 0.29 between an optical screen and electrochemistry on shared molecules), so a task never mixes two sources.

## Data

All measurements: aluminium alloy AA2024 in NaCl solution, organic inhibitors at 1 mM.

| Source | Laboratory and method | Molecules | Licence |
|---|---|---|---|
| `ozkan2024` | Hereon (Özkan et al., *npj Mater. Degrad.* 2024): linear polarisation resistance averaged over 24 h, 3 replicates, 0.1 M NaCl | 73 | CC BY 4.0 |
| `harvey2011` | CSIRO (Harvey et al., *Corros. Sci.* 2011): weight loss after 28 days, via Winkler et al., *Green Chem.* 2014 | 23 | CC BY 3.0 |

Items per split (train / dev / test): `predict` 66 / 8 / 22, `compare` 453 / 15 / 103. Details: [`lean_corrosion_env/items/summary.json`](lean_corrosion_env/items/summary.json). Licences, exclusions and attribution text: [LICENSES.md](LICENSES.md).

A third source, the CSIRO optical screen (Winkler et al. 2016), was removed: its rankings were not learnable across scaffolds (random forest +0.02 on test pairs, chance = 0). See [`archive/winkler2016/`](archive/winkler2016/README.md).

## What the reward measures

**Noise tolerance** `tol` = 25 IE points: the pooled standard deviation between replicates in Özkan 2024 (25.1). Harvey 2011 publishes no replicates, so the same value is used there as an estimate.

- `predict`: loss `L(x) = max(|x − y| − tol, 0)`, so errors inside the measurement noise cost nothing. Reward = `(L(c) − L(pred)) / tol`, where `c` is the constant that minimises the mean loss on the train split of that source. Answering `c` scores exactly 0, and no constant beats 0 on the train split. The reward is not clipped, because clipping would let some constants score above 0. Example: an answer 50 points closer to the truth than `c`, beyond the noise, scores +2.
- `compare`: pairs whose measured difference is below `tol` are excluded. The A/B order is balanced, so always answering `A` scores about 0.
- An unparseable answer, several `<answer>` tags, a number outside [-100, 100], `nan`, `inf` or `1e2`: `predict` scores as the worst number for that item, `compare` scores -1.

The tests check all of this: no constant earns points, random answers lose, malformed answers never pay ([`tests/test_env.py`](tests/test_env.py)).

**Splits.** By Bemis-Murcko scaffold, 60 / 10 / 30 %, with the same assignment in every source: a scaffold seen in training never appears in dev or test. The test split is large because the sources are small.

**Hidden test.** `items/hidden/test.jsonl` is not in the repository; only its SHA-256 is (`items/test.sha256`). The tests check that it was never committed. Honest limit: the sources are public, so anyone can rebuild the test set. Hiding it protects against accidental contamination (crawled copies of this repository), not against deliberate cheating. The truly hidden test will be new measurements from the project's own bench.

## Baselines (test split, mean reward per item)

| Task / source | n | constant | random | random forest on Morgan fingerprints | oracle |
|---|---|---|---|---|---|
| predict / ozkan2024 | 15 | +0.00 | −0.70 | +0.61 | +1.36 |
| predict / harvey2011 | 7 | +0.00 | +0.51 | +0.59 | +1.96 |
| compare / ozkan2024 | 86 | +0.00 | −0.07 | +0.65 | +1.00 |
| compare / harvey2011 | 17 | +0.06 | +0.06 | +0.53 | +1.00 |

The random forest ranks 82 % of the Özkan test pairs correctly. Full table, all splits: [BASELINES.md](BASELINES.md).

Zero-shot LLMs (December 2026, temperature 0, reasoning effort medium; script [`llm_baseline.py`](lean_corrosion_env/llm_baseline.py)):

| Task / source | qwen4-35b-a3b | qwen3.8-27b | qwen4-max | claude-opus-5.5 |
|---|---|---|---|---|
| predict / ozkan2024 | −0.19 | −0.17 | +0.27 | +0.32 |
| predict / harvey2011 | +0.42 | +0.21 | +1.11 | +0.94 |
| compare / ozkan2024 | +0.33 | +0.37 | +0.49 | +0.77 |
| compare / harvey2011 | +0.76 | +0.76 | +0.88 | +0.88 |

Scores rise with model size and no model reaches the oracle. The best LLM beats the random forest on `compare` but not on `predict / ozkan2024`. The sources are published (2011, 2024), so part of an LLM's score may come from memory. Malformed answers (9 % for the smallest model, under 1 % for the others) score as the worst answer.

## Limits

- **Small.** 80 distinct molecules (96 measurements); test groups of 7 to 86 items. Scores on groups below 20 items are indicative only.
- **One alloy, one electrolyte.** AA2024 in NaCl. Nothing here says anything about steel, concrete or other media.
- **Noise estimated, not measured, for Harvey 2011.**
- **Public sources.** The hidden test protects against contamination, not against cheating (see above).

## Run an evaluation

```bash
pip install -e ".[test]"
python -m pytest                              # anti-cheat, splits, leaks, format. Standalone checkout: the tests
                                              # that rebuild items from the raw sources are skipped; tests/test_shipped.py runs.

pip install -e ".[verifiers]"                 # Prime Intellect verifiers, v1 API: >=0.5.1,<0.6
vf-validate lean_corrosion_env -n 1 --only-setup --runtime.type subprocess   # default runtime is Prime's cloud (needs `prime login`)
vf-run lean_corrosion_env -n 20 -r 1          # model and endpoint flags: see `vf-run --help` (untested here)
# The verifiers CLI imports the Unix-only fcntl module: use Linux or macOS.
```

From Python, without any RL framework:

```python
import json
from lean_corrosion_env.reward import score
items = [json.loads(l) for l in open("lean_corrosion_env/items/dev.jsonl")]
print(score(items[0], "<answer>42</answer>"))
```

Taskset options (`CorrosionConfig`): `split` = train / dev / test, `task_kind` = predict / compare / both, `source` = ozkan2024 / harvey2011 / all. The test split needs `items/hidden/test.jsonl`, which is not distributed.

## Why `verifiers`

We compared Prime Intellect's [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) (MIT) and NVIDIA [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) (Apache-2.0) from their documentation, December 2026. `verifiers` is a single Python package where a single-turn task is a `Taskset` plus one `@vf.reward` method, published on the Environments Hub. NeMo Gym needs Python ≥ 3.13.14, the full monorepo and three cooperating servers. For a reward that is one Python function, `verifiers` is far lighter. The v1 API is recent, so the version range is narrow (tested with verifiers 0.5.1 and 0.5.2.dev22). All logic (prompts, parsing, rewards) lives in framework-free code (`reward.py` uses only the standard library); porting means rewriting only `vf_taskset.py`.

## Layout

```
lean_corrosion_env/
  reward.py        parsing and rewards (standard library only)
  tasks.py         splits, items, prompts
  data.py, build.py, archive.py   rebuild the items from the raw sources (needs the parent project's data/)
  baselines.py     constant, random, random forest, oracle
  llm_baseline.py  zero-shot LLM through an OpenAI-compatible API
  vf_taskset.py    verifiers v1 adapter
  items/           train.jsonl, dev.jsonl, summary.json, test.sha256
archive/winkler2016/   removed tasks, with the reason
tests/
```

## Licences and attribution

Code: MIT. Task data: CC BY 4.0, derived from: C. Özkan et al., *npj Mater. Degrad.* (2024), https://doi.org/10.1038/s41529-024-00435-z, CC BY 4.0; T. G. Harvey et al., *Corros. Sci.* 53 (2011) 2184-2190, via D. A. Winkler et al., *Green Chem.* 16 (2014) 3349, https://doi.org/10.1039/c3gc42540a, CC BY 3.0. Archived data: Winkler et al., *Corros. Sci.* 106 (2016), via DATACORTECH (Galvão et al. 2024), CC BY 4.0. See [LICENSES.md](LICENSES.md).
