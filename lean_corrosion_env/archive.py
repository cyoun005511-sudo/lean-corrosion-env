"""Write the archived Winkler 2016 tasks to env/archive/winkler2016/ (train and dev only).

    python -m lean_corrosion_env.archive

The test items of the archived source are not written: their molecules would reveal which scaffolds are in
the hidden test split shared by all sources.
"""
from __future__ import annotations

import json
from pathlib import Path

from .build import write_jsonl
from .data import ARCHIVED_SOURCES, load_all
from .tasks import add_splits, compare_items, predict_items

ARCHIVE = Path(__file__).resolve().parents[1] / "archive" / "winkler2016"


def main():
    d = add_splits(load_all(include_archived=True))
    d = d[d["source"].isin(ARCHIVED_SOURCES)]
    items = [i for i in compare_items(d) if i.split in ("train", "dev")]
    counts = {}
    for split in ("train", "dev"):
        part = [i for i in items if i.split == split]
        write_jsonl(ARCHIVE / f"compare_{split}.jsonl", part)
        counts[split] = len(part)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
