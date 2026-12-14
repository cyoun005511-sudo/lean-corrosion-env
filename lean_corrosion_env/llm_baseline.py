"""Zero-shot LLM baseline through any OpenAI-compatible chat endpoint (standard library only).

    set LLM_BASE_URL=https://api.openai.com/v1   LLM_API_KEY=...   LLM_MODEL=...
    python -m lean_corrosion_env.llm_baseline --split dev [--limit 50]

Costs money: one request per item. Nothing is sent unless you run it yourself.
Writes env/results/llm_<model>_<split>.jsonl (one line per item) and prints the mean reward per group.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path

from .reward import SYSTEM_PROMPT, parse_choice, parse_number, score

ENV = Path(__file__).resolve().parents[1]


def _read_items(split):
    items = Path(__file__).resolve().parent / "items"
    path = items / ("hidden" if split == "test" else "") / f"{split}.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def ask(base_url, key, model, prompt, temperature=0.0):
    body = json.dumps({"model": model, "temperature": temperature, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""   # some reasoning models return null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    base, key, model = os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], os.environ["LLM_MODEL"]
    items = _read_items(a.split)[: a.limit]
    out = ENV / "results" / f"llm_{model.replace('/', '_')}_{a.split}.jsonl"
    out.parent.mkdir(exist_ok=True)
    groups = defaultdict(list)
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            reply = ask(base, key, model, it["prompt"])   # network errors raise: they are not wrong answers
            r = score(it, reply)
            parse = parse_number if it["task"] == "predict" else parse_choice
            ok = float(parse(reply or "") is not None)    # same as the `parsed` metric of the verifiers adapter
            groups[(it["task"], it["source"])].append((r, ok))
            f.write(json.dumps({"id": it["id"], "reply": reply, "reward": r, "parsed": ok}, ensure_ascii=False) + "\n")
    for (task, source), rows in sorted(groups.items()):
        rs, oks = zip(*rows)
        print(f"{a.split} {task} {source} n={len(rs)} mean={statistics.mean(rs):+.2f} parsed={statistics.mean(oks):.0%}")


if __name__ == "__main__":
    main()
