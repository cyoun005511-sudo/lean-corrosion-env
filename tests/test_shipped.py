"""Tests on the shipped task files only (train, dev): run in a standalone checkout, without the raw sources."""
import json
from collections import Counter

import numpy as np
import pytest

from lean_corrosion_env.build import OUT
from lean_corrosion_env.reward import score


def _load(split):
    return [json.loads(x) for x in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


TRAIN, DEV = _load("train"), _load("dev")


def test_files_present_and_split_labels():
    assert TRAIN and DEV
    assert all(i["split"] == "train" for i in TRAIN) and all(i["split"] == "dev" for i in DEV)
    assert not {i["id"] for i in TRAIN} & {i["id"] for i in DEV}


def test_no_scaffold_shared_between_train_and_dev():
    scaf = lambda items: {i["info"]["scaffold"] for i in items if i["task"] == "predict"}
    assert not scaf(TRAIN) & scaf(DEV)


@pytest.mark.parametrize("source", sorted({i["source"] for i in TRAIN if i["task"] == "predict"}))
def test_no_constant_beats_zero_on_train(source):
    its = [i for i in TRAIN if i["task"] == "predict" and i["source"] == source]
    for c in np.arange(-100, 100.5, 0.5):
        assert np.mean([score(i, f"<answer>{c:g}</answer>") for i in its]) <= 1e-9, c


def test_random_numbers_lose_and_oracle_wins():
    rng = np.random.default_rng(0)
    its = [i for i in TRAIN + DEV if i["task"] == "predict"]
    assert np.mean([score(i, f"<answer>{rng.uniform(-100, 100):.1f}</answer>") for i in its for _ in range(20)]) < 0
    assert np.mean([score(i, f"<answer>{i['info']['ie']}</answer>") for i in its]) > 0.5


def test_compare_balanced_and_constant_is_chance():
    for (split, src), n in Counter((i["split"], i["source"]) for i in TRAIN + DEV if i["task"] == "compare").items():
        a = sum(1 for i in TRAIN + DEV if i["task"] == "compare" and i["split"] == split
                and i["source"] == src and i["answer"] == "A")
        assert abs(2 * a - n) <= 1
    for i in TRAIN + DEV:
        if i["task"] == "compare":
            assert abs(i["info"]["ie_a"] - i["info"]["ie_b"]) > i["info"]["tolerance"]


def test_test_hash_published():
    line = (OUT / "test.sha256").read_text().split()
    assert len(line[0]) == 64 and line[1] == "hidden/test.jsonl"
