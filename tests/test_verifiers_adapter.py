"""Runs only when verifiers is installed (pip install -e .[verifiers])."""
import asyncio

import pytest

pytest.importorskip("verifiers.v1")

from lean_corrosion_env import CorrosionTaskset  # noqa: E402
from lean_corrosion_env.vf_taskset import CorrosionConfig  # noqa: E402


class FakeTrace:
    def __init__(self, text):
        self.last_reply = text


def test_taskset_loads_and_scores():
    tasks = list(CorrosionTaskset(CorrosionConfig(split="dev")))
    assert tasks and all(t.data.system_prompt for t in tasks)
    for t in tasks:
        it = t.data.item
        good = f"<answer>{it['info']['ie'] if it['task'] == 'predict' else it['answer']}</answer>"
        assert asyncio.run(t.inhibition_reward(FakeTrace(good))) >= 0
        assert asyncio.run(t.parsed(FakeTrace(good))) == 1.0
        assert asyncio.run(t.parsed(FakeTrace("no answer"))) == 0.0


def test_filters():
    p = list(CorrosionTaskset(CorrosionConfig(split="train", task_kind="predict", source="ozkan2024")))
    assert p and all(t.data.item["task"] == "predict" and t.data.item["source"] == "ozkan2024" for t in p)
