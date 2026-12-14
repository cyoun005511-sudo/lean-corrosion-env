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
import random
import statistics
import threading
import time
import http.client
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .reward import SYSTEM_PROMPT, parse_choice, parse_number, score

ENV = Path(__file__).resolve().parents[1]


def _read_items(split):
    items = Path(__file__).resolve().parent / "items"
    path = items / ("hidden" if split == "test" else "") / f"{split}.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "8000"))     # caps the cost of one reply (reasoning included)
BUDGET = float(os.environ.get("LLM_BUDGET_USD", "inf"))          # total spend allowed, all runs sharing the ledger
LEDGER = Path(os.environ.get("LLM_LEDGER", ENV / "results" / "spend.jsonl"))
RESERVE = float(os.environ.get("LLM_BUDGET_RESERVE", "0.5"))    # stop this far below BUDGET: requests in flight still cost
CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "8"))
_lock = threading.Lock()


def _ledgers():
    # One file per process (LEDGER stem + pid): parallel runs never write to the same file.
    return [LEDGER] + sorted(LEDGER.parent.glob(LEDGER.stem + ".*" + LEDGER.suffix))


def spent():
    total = 0.0
    for f in _ledgers():
        if f.exists():
            for x in f.read_text(encoding="utf-8").splitlines():
                try:
                    total += json.loads(x)["cost"]
                except (ValueError, KeyError):
                    pass            # line being written by another process, or damaged
    return total


def ask(base_url, key, model, prompt, temperature=0.0, system=SYSTEM_PROMPT):
    """Returns (reply, cost in USD as reported by the provider, 0 if not reported). Logs the cost to LEDGER."""
    if spent() >= BUDGET - RESERVE:
        raise SystemExit(f"budget reached: {spent():.2f} USD of {BUDGET:.2f} (reserve {RESERVE:.2f})")
    body = json.dumps({"model": model, "temperature": temperature, "max_tokens": MAX_TOKENS,
                       "usage": {"include": True},     # OpenRouter: report the real cost of the call
                       "reasoning": {"effort": os.environ.get("LLM_REASONING_EFFORT", "medium")},
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for attempt in range(12):                        # retry on rate limit, server errors and timeouts
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            if "choices" in d:
                break
            err = RuntimeError(str(d.get("error"))[:300])
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429, 500, 502, 503, 504):
                raise
            err = e
            wait = e.headers.get("Retry-After") if e.headers else None
            if wait and wait.isdigit():
                time.sleep(min(120, int(wait)))
        except (urllib.error.URLError, http.client.HTTPException, ValueError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(min(60, 2 ** attempt) + random.random())
    else:
        raise RuntimeError(f"gave up after retries: {err}")
    cost = float((d.get("usage") or {}).get("cost") or 0.0)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with _lock, LEDGER.with_name(f"{LEDGER.stem}.{os.getpid()}{LEDGER.suffix}").open("a", encoding="utf-8") as f:
        ch = d["choices"][0]
        msg = ch.get("message") or {}
        f.write(json.dumps({"model": model, "cost": cost, "usage": d.get("usage"),
                            "finish_reason": ch.get("finish_reason"), "content_empty": not msg.get("content"),
                            "answer_in_reasoning": "<answer>" in str(msg.get("reasoning") or "")}) + "\n")
    return d["choices"][0]["message"]["content"] or "", cost   # some reasoning models return null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    base, key, model = os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], os.environ["LLM_MODEL"]
    items = _read_items(a.split)[: a.limit]
    out = ENV / "results" / f"llm_{model.replace('/', '_')}_{a.split}.jsonl"
    out.parent.mkdir(exist_ok=True)
    # Resume: items already in the file are kept and skipped (nothing is overwritten).
    done = {json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()} if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"{model} {a.split}: {len(done)} already done, {len(todo)} to run")

    def run(it):
        reply, _ = ask(base, key, model, it["prompt"])   # network errors raise: they are not wrong answers
        parse = parse_number if it["task"] == "predict" else parse_choice
        ok = float(parse(reply or "") is not None)       # same as the `parsed` metric of the verifiers adapter
        line = json.dumps({"id": it["id"], "reply": reply, "reward": score(it, reply), "parsed": ok}, ensure_ascii=False)
        with _lock, out.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    with ThreadPoolExecutor(CONCURRENCY) as ex:
        list(ex.map(run, todo))
    by_id = {it["id"]: it for it in items}
    groups = defaultdict(list)
    for x in out.read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            if d["id"] in by_id:
                it = by_id[d["id"]]
                groups[(it["task"], it["source"])].append((d["reward"], d["parsed"]))
    print(f"spent so far (ledger {LEDGER.name}): {spent():.3f} USD")
    for (task, source), rows in sorted(groups.items()):
        rs, oks = zip(*rows)
        print(f"{a.split} {task} {source} n={len(rs)} mean={statistics.mean(rs):+.2f} parsed={statistics.mean(oks):.0%}")


if __name__ == "__main__":
    main()
