# Lean corrosion environment

An RL / evaluation environment where a model reads a molecule (SMILES) and the conditions of a real experiment, predicts the result, and is scored against the measurement. Domain: organic corrosion inhibitors for aluminium alloy AA2024 in NaCl solution. Part of the *Lean de la corrosion* project.

## Tasks

| Task | Input | Output | Reward |
|---|---|---|---|
| `predict` | one molecule + the conditions of one laboratory | inhibition efficiency IE in % (-100 to 100) | skill over the best constant answer, with a dead zone equal to the measurement noise (see below) |
| `compare` | two molecules measured by the same laboratory under the same conditions | `A` or `B`: which protects better | +1 correct, -1 wrong |

The answer goes in `<answer>...</answer>`, exactly once. Reasoning before it is allowed.

**One laboratory per task.** Agreement between laboratories is weak (Spearman ρ = 0.29 between the optical screen and LPR on shared molecules, see `../docs/donnees-comparables.md`), so a task never mixes two sources.

### Data

| Source | Lab, method | Molecules | Tasks |
|---|---|---|---|
| `ozkan2024` | Hereon, LPR averaged over 24 h, 3 replicates | 73 | predict, compare |
| `winkler2016` | CSIRO, optical rating, 24 h, pH 4 and 10 | 101 (202 conditions) | compare only |
| `harvey2011` | CSIRO, weight loss, 28 days | 23 | predict, compare (small, indicative) |

`winkler2016` is not used for `predict`: its IE spread (SD 21 points) is below the measurement noise we assume (25 points), so even a perfect answer barely beats a constant (oracle reward about +0.1). Licences and exclusions: [LICENSES.md](LICENSES.md).

Counts per split: [`lean_corrosion_env/items/summary.json`](lean_corrosion_env/items/summary.json).

### Rewards

Noise tolerance `tol` = 25 IE points: the pooled SD between replicates in Özkan 2024 (25.1, `../sim/out/ozkan_stats.json`). The other sources publish no replicates, so the same value is used there as an **estimate**.

- `predict`: loss `L(x) = max(|x − y| − tol, 0)`, so errors inside the noise cost nothing. Reward `= (L(c) − L(pred)) / tol`, where `c` is the constant minimising the mean loss on the train split of that source. Answering `c` scores exactly 0, and no constant beats 0 on the train split. Not clipped, because clipping would let some constants score above 0. Example: being 50 points closer to the truth than `c`, beyond the noise, scores +2.
- `compare`: pairs whose measured difference is below `tol` are excluded. The A/B order is balanced, so always answering `A` scores about 0.
- An unparseable answer, several `<answer>` tags, a number outside [-100, 100], `nan`, `inf` or `1e2`: `predict` scores as the worst number for that item, `compare` scores -1.

### Splits

By Bemis-Murcko scaffold (acyclic molecules each form their own group), 60 / 10 / 30 %, with the same assignment in every source: a scaffold seen in training never appears in dev or test, whichever laboratory measured it. Test is large because the sources are small.

**Hidden test.** `items/hidden/test.jsonl` is not committed; only its SHA-256 is (`items/test.sha256`). Rebuild it with `python -m lean_corrosion_env.build`. Honest limit: all sources are public, so anyone can rebuild the test set. Hiding it protects against accidental contamination (crawled copies of this repository), not against deliberate cheating. The truly hidden test will be new measurements from the project's own bench.

## Baselines

Full table: [BASELINES.md](BASELINES.md). Test split, mean reward per item:

| Task / source | n | constant | random | random forest (Morgan FP) | oracle |
|---|---|---|---|---|---|
| predict / ozkan2024 | 15 | +0.00 | −0.70 | +0.61 | +1.36 |
| predict / harvey2011 | 7 | +0.00 | +0.51 | +0.59 | +1.96 |
| compare / ozkan2024 | 86 | +0.00 | −0.07 | +0.65 | +1.00 |
| compare / winkler2016 | 172 | +0.00 | +0.06 | +0.02 | +1.00 |
| compare / harvey2011 | 17 | +0.06 | +0.06 | +0.53 | +1.00 |

Reading: a random forest on fingerprints ranks Özkan molecules well (+0.65, i.e. 82 % of pairs right) but does nothing on the optical screen across scaffolds (+0.02). Groups below 20 items are indicative only. The zero-shot LLM baseline is not run yet: it needs an API key, i.e. spending (`lean_corrosion_env/llm_baseline.py`).

## Format: why `verifiers`

We compared Prime Intellect's [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) (MIT) and NVIDIA [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) (Apache-2.0) from their documentation, December 2026.

- `verifiers`: one Python package (Python 3.11+); a single-turn task is a `Taskset` that yields tasks and one `@vf.reward` method. Published on the Environments Hub with `prime env push`.
- NeMo Gym: Python ≥ 3.13.14, a clone of the monorepo, and three cooperating servers (agent, model, resources server) plus a YAML config per environment. Built for large tool-using environments.

For a single-turn task with a reward that is one Python function, `verifiers` is far lighter, and the Hub gives the visibility we want. NeMo Gym can also run `verifiers` environments through its bridge. Caveat: the `verifiers` v1 API is weeks old (v0, with `load_environment` / `SingleTurnEnv`, is deprecated), so the version is pinned (`verifiers==0.5.1`).

All the logic (prompts, parsing, rewards) is framework-free (`reward.py`, standard library only); `vf_taskset.py` is a thin adapter. Porting to another framework means rewriting only that file.

## Use

```bash
cd env
pip install -e ".[test]"
python -m lean_corrosion_env.build        # writes items/ (train, dev, and the hidden test)
python -m lean_corrosion_env.baselines    # writes BASELINES.md
python -m pytest                           # anti-cheat, splits, format, adapter

pip install -e ".[verifiers]"             # then, on Linux/macOS:
vf-validate lean_corrosion_env -n 1 --only-setup
```

Tested on Windows with Python 3.12: build, baselines, the 37 tests, and the `verifiers` adapter (loading and scoring tasks). Not tested: the `vf-validate` / `vf-run` command-line tools, which import the Unix-only `fcntl` module and fail on Windows. To check on Linux before publishing.

## Layout

```
lean_corrosion_env/
  reward.py        parsing + rewards (stdlib only)
  tasks.py         splits, items, prompts
  data.py          loads the raw sources from ../data
  build.py         writes items/
  baselines.py     constant, random, random forest, oracle
  llm_baseline.py  zero-shot LLM via an OpenAI-compatible API (not run)
  vf_taskset.py    verifiers v1 adapter
  items/           train.jsonl, dev.jsonl, summary.json, test.sha256 (hidden/ is not committed)
tests/
```
