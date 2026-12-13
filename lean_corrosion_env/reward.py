"""Answer parsing and rewards. Standard library only, so the environment runs without RDKit or pandas.

Rewards are signed so that guessing earns nothing on average:
- predict: skill over the best constant answer, with a dead zone equal to the noise SD (tol).
  Loss L(x) = max(|x - y| - tol, 0): errors inside the measurement noise cost nothing.
  reward = (L(c) - L(pred)) / tol, where c is the constant that minimises the mean loss on the train split
  of that source (stored in the item as info.baseline). Answering c gives exactly 0; on the train split no
  constant can beat 0, since c is optimal there. Not clipped on purpose: clipping would let some constants
  score above 0. Range: about [-7, +7] with tol = 25.
  Example with tol = 25: an answer 50 points closer to the truth than c (beyond the noise) scores +2.
- compare: +1 correct, -1 wrong. A/B order is balanced so that "always A" scores about 0.
- Unparseable or out-of-range answer: predict -> scored as the worst possible number for that item
  (-100 or +100, whichever is farther from the truth); compare -> -1. So format games never pay.
"""
from __future__ import annotations

import math
import re

IE_MIN, IE_MAX = -100.0, 100.0

SYSTEM_PROMPT = (
    "You are an expert in corrosion science. You may reason first, then give the final answer "
    "exactly once, inside <answer></answer> tags."
)

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)\s*%?$")


def extract_answer(text) -> str | None:
    """Exactly one <answer> tag, else None (several tags = hedging, refused)."""
    if not isinstance(text, str):
        return None
    found = _ANSWER.findall(text)
    return found[0].strip() if len(found) == 1 else None


def parse_number(text) -> float | None:
    a = extract_answer(text)
    if a is None or len(a) > 32 or not _NUMBER.match(a):
        return None
    x = float(a.rstrip("%").strip())
    if not math.isfinite(x) or x < IE_MIN or x > IE_MAX:
        return None
    return x


def parse_choice(text) -> str | None:
    a = extract_answer(text)
    if a is None:
        return None
    a = a.strip().upper()
    return a if a in ("A", "B") else None


def deadzone_loss(x: float, y: float, tol: float) -> float:
    return max(abs(x - y) - tol, 0.0)


def predict_reward(pred: float | None, truth: float, baseline: float, tol: float) -> float:
    if pred is None:
        pred = IE_MIN if truth > (IE_MIN + IE_MAX) / 2 else IE_MAX
    return (deadzone_loss(baseline, truth, tol) - deadzone_loss(pred, truth, tol)) / tol


def compare_reward(choice: str | None, answer: str) -> float:
    if choice is None:
        return -1.0
    return 1.0 if choice == answer else -1.0


def score(item: dict, completion) -> float:
    """Reward of one completion for one task item (a dict as stored in items/*.jsonl)."""
    if item["task"] == "predict":
        i = item["info"]
        return predict_reward(parse_number(completion), i["ie"], i["baseline"], i["tolerance"])
    if item["task"] == "compare":
        return compare_reward(parse_choice(completion), item["answer"])
    raise ValueError(f"unknown task {item['task']!r}")
