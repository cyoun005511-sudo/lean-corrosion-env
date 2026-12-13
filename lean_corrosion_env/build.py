"""Write the task files.

    python -m lean_corrosion_env.build        (from env/, or with env/ on PYTHONPATH)

Outputs:
- env/lean_corrosion_env/items/train.jsonl, env/lean_corrosion_env/items/dev.jsonl : public.
- env/lean_corrosion_env/items/hidden/test.jsonl              : NOT committed (.gitignore). Only its SHA-256 is published
                                            (env/lean_corrosion_env/items/test.sha256) so a score can be checked against it.

Honest limit: every source is public, so a determined person can rebuild the test set. The hidden file
protects against accidental contamination (crawlers, copies of this repo in training data), not against
cheating. The real hidden test will be new measurements from the project's own bench.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .data import load_all
from .tasks import add_splits, compare_items, predict_items

ENV = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "items"   # inside the package, so it ships with it


def build_items():
    d = add_splits(load_all())
    return d, predict_items(d) + compare_items(d)


def write_jsonl(path: Path, items) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(i.to_dict(), ensure_ascii=False, sort_keys=True) + "\n" for i in items)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    d, items = build_items()
    summary = {}
    for split in ("train", "dev", "test"):
        part = [i for i in items if i.split == split]
        path = OUT / ("hidden" if split == "test" else "") / f"{split}.jsonl"
        digest = write_jsonl(path, part)
        if split == "test":
            (OUT / "test.sha256").write_text(f"{digest}  hidden/test.jsonl\n", encoding="utf-8", newline="\n")
        summary[split] = {f"{t}/{s}": sum(1 for i in part if i.task == t and i.source == s)
                          for t in ("predict", "compare") for s in sorted(d["source"].unique())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
