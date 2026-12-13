"""Anti-cheat, split and format tests.   Run from env/:  python -m pytest tests"""
import hashlib
import json
import math
from collections import Counter

import numpy as np
import pytest

from lean_corrosion_env.build import OUT, build_items
from lean_corrosion_env.reward import parse_choice, parse_number, score
from lean_corrosion_env.tasks import PREDICT_SOURCES


RAW = OUT.parents[2] / "data" / "ozkan2024"


@pytest.fixture(scope="module")
def built():
    if not RAW.exists():
        pytest.skip("raw sources not available (standalone checkout): see tests/test_shipped.py")
    return build_items()


def _items(built, split=None, task=None, source=None):
    _, items = built
    return [i.to_dict() for i in items
            if (split is None or i.split == split) and (task is None or i.task == task)
            and (source is None or i.source == source)]


# ------------------------------------------------------------ anti-cheat

@pytest.mark.parametrize("source", PREDICT_SOURCES)
def test_no_constant_beats_zero_on_train(built, source):
    its = _items(built, "train", "predict", source)
    for c in np.arange(-100, 100.5, 0.5):
        assert np.mean([score(i, f"<answer>{c:g}</answer>") for i in its]) <= 1e-9, c


@pytest.mark.parametrize("source", PREDICT_SOURCES)
def test_random_numbers_lose(built, source):
    rng = np.random.default_rng(1)
    its = _items(built, None, "predict", source)
    r = [score(i, f"<answer>{rng.uniform(-100, 100):.1f}</answer>") for i in its for _ in range(20)]
    assert np.mean(r) < 0


def test_compare_constant_and_random_are_chance(built):
    its = _items(built, None, "compare")
    rng = np.random.default_rng(2)
    for const in ("A", "B"):
        assert abs(np.mean([score(i, f"<answer>{const}</answer>") for i in its])) < 0.02
    assert abs(np.mean([score(i, f"<answer>{rng.choice(['A', 'B'])}</answer>") for i in its])) < 0.1


def test_oracle_scores_positive(built):
    p = _items(built, None, "predict")
    assert np.mean([score(i, f"<answer>{i['info']['ie']}</answer>") for i in p]) > 0.5
    c = _items(built, None, "compare")
    assert all(score(i, f"<answer>{i['answer']}</answer>") == 1 for i in c)


BAD = ["", "42", "<answer></answer>", "<answer>42</answer><answer>43</answer>", "<answer>nan</answer>",
       "<answer>inf</answer>", "<answer>1e2</answer>", "<answer>101</answer>", "<answer>-100.5</answer>",
       "<answer>40 or 60</answer>", "<answer>between 10 and 90</answer>", "<answer>A</answer>",
       "<answer>" + "9" * 100 + "</answer>", None, 42]


@pytest.mark.parametrize("bad", BAD)
def test_bad_number_format_is_worst(built, bad):
    for it in _items(built, "dev", "predict"):
        assert parse_number(bad) is None
        i = it["info"]
        worst = min(score(it, "<answer>-100</answer>"), score(it, "<answer>100</answer>"))
        assert score(it, bad) == pytest.approx(worst)


@pytest.mark.parametrize("bad", ["", "A", "<answer>A</answer> <answer>B</answer>", "<answer>A or B</answer>",
                                 "<answer>both</answer>", "<answer>AB</answer>", None])
def test_bad_choice_format_scores_minus_one(built, bad):
    assert parse_choice(bad) is None
    for it in _items(built, "dev", "compare")[:5]:
        assert score(it, bad) == -1


def test_answer_parsing_accepts_reasonable_forms():
    assert parse_number("I think... <answer> 42.5 % </answer>") == 42.5
    assert parse_number("<ANSWER>-30</ANSWER>") == -30
    assert parse_choice("<answer> b </answer>") == "B"


# ------------------------------------------------------------ splits and pairs

def test_scaffolds_do_not_cross_splits(built):
    d, _ = built
    assert (d.groupby("scaffold")["split"].nunique() == 1).all()
    assert (d.groupby("parent_smiles")["split"].nunique() == 1).all()


def test_pairs_one_lab_one_condition_and_above_noise(built):
    d, _ = built
    for it in _items(built, None, "compare"):
        i = it["info"]
        assert abs(i["ie_a"] - i["ie_b"]) > i["tolerance"]
        same = d[(d["source"] == it["source"]) & (d["split"] == it["split"])]
        for s in (i["smiles_a"], i["smiles_b"]):
            rows = same[same["parent_smiles"] == s]
            rows = rows if i["pH"] is None else rows[rows["pH"] == i["pH"]]
            assert len(rows) == 1


def test_compare_order_is_balanced(built):
    for (split, src), n in Counter((i["split"], i["source"]) for i in _items(built, None, "compare")).items():
        a = sum(1 for i in _items(built, split, "compare", src) if i["answer"] == "A")
        assert abs(2 * a - n) <= 1


def test_prompts_do_not_leak_the_answer(built):
    for it in _items(built, None, "predict"):
        assert f"<answer>{it['answer']}</answer>" not in it["prompt"]
        assert it["info"]["name"] not in it["prompt"]   # the name is not given, only the structure


def test_shipped_files_match_build_and_hide_test(built):
    _, items = built
    for split in ("train", "dev"):
        lines = (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        assert {json.loads(x)["id"] for x in lines} == {i.id for i in items if i.split == split}
        assert all(json.loads(x)["split"] == split for x in lines)
    test_ids = {i.id for i in items if i.split == "test"}
    public = (OUT / "train.jsonl").read_text(encoding="utf-8") + (OUT / "dev.jsonl").read_text(encoding="utf-8")
    assert not any(t in public for t in test_ids)
    hidden = OUT / "hidden" / "test.jsonl"
    if hidden.exists():
        digest = hashlib.sha256(hidden.read_bytes()).hexdigest()
        assert (OUT / "test.sha256").read_text().split()[0] == digest


def test_targets_in_range(built):
    for it in _items(built, None, "predict"):
        assert -100 <= it["info"]["ie"] <= 100 and math.isfinite(it["info"]["baseline"])


# ------------------------------------------------------------ leaks of the hidden test

def test_archive_has_no_test_items(built):
    from lean_corrosion_env.archive import ARCHIVE
    from lean_corrosion_env.data import load_all
    from lean_corrosion_env.tasks import add_splits
    test_smiles = set(add_splits(load_all(include_archived=True)).query("split == 'test'")["parent_smiles"])
    for f in ARCHIVE.glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            it = json.loads(line)
            assert it["split"] != "test"
            assert not {it["info"]["smiles_a"], it["info"]["smiles_b"]} & test_smiles


def test_hidden_test_never_tracked_by_git():
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git not available")
    root = OUT.parents[1]
    r = subprocess.run(["git", "log", "--all", "--format=%H", "--", "lean_corrosion_env/items/hidden"],
                       cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    assert r.stdout.strip() == "", "the hidden test was committed at some point"
    ignored = subprocess.run(["git", "check-ignore", "-q", "lean_corrosion_env/items/hidden/test.jsonl"], cwd=root)
    assert ignored.returncode == 0, "items/hidden/ must be git-ignored"
