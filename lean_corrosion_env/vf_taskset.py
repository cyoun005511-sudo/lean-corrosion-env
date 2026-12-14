"""Adapter for Prime Intellect `verifiers` (v1 API, tested with verifiers 0.5.1 and 0.5.2.dev22).

Install: pip install -e env[verifiers]     Check: vf-validate lean_corrosion_env -n 1 --only-setup --runtime.type subprocess
All the logic (prompts, parsing, rewards) lives in tasks.py; this file only wraps it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from .reward import SYSTEM_PROMPT, parse_choice, parse_number, score

ITEMS = Path(__file__).resolve().parent / "items"


class CorrosionConfig(vf.TasksetConfig):
    split: Literal["train", "dev", "test"] = "train"
    task_kind: Literal["predict", "compare", "both"] = "both"
    source: Literal["ozkan2024", "harvey2011", "all"] = "all"


class CorrosionData(vf.TaskData):
    item: dict
    """The full task item (task, source, answer, info) the reward is computed from."""


class CorrosionTask(vf.Task[CorrosionData, vf.State, vf.TaskConfig]):
    @vf.reward
    async def inhibition_reward(self, trace) -> float:
        return score(self.data.item, trace.last_reply)

    @vf.metric
    async def parsed(self, trace) -> float:
        """1 if the reply had exactly one well-formed answer (tracks format errors separately)."""
        parse = parse_number if self.data.item["task"] == "predict" else parse_choice
        return float(parse(trace.last_reply) is not None)


def read_items(split: str) -> list[dict]:
    path = ITEMS / ("hidden" if split == "test" else "") / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m lean_corrosion_env.build` (the test split is not shipped).")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class CorrosionTaskset(vf.Taskset[CorrosionTask, CorrosionConfig]):
    def load(self):
        c = self.config
        for it in read_items(c.split):
            if c.task_kind != "both" and it["task"] != c.task_kind:
                continue
            if c.source != "all" and it["source"] != c.source:
                continue
            yield CorrosionTask(
                CorrosionData(id=it["id"], name=f"{it['task']}/{it['source']}", prompt=it["prompt"],
                              system_prompt=SYSTEM_PROMPT, item=it),
                c.task)
