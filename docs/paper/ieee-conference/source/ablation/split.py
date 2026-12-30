"""Deterministic development/test split of the 250 benchmark questions.

Development: for each repository and each of the five question categories, the
two questions whose SHA-256 of "project|id" sorts first (5 x 5 x 2 = 50).
Test: the other 200. All settings changed after run 1 were chosen on the
development questions only.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

PROJECTS = ("fastapi/fastapi", "pallets/click", "psf/black", "psf/requests", "pydantic/pydantic")


def dev_ids(dataset_dir=Path("eval/datasets")):
    groups = defaultdict(list)
    for name in PROJECTS:
        slug = name.replace("/", "_")
        for line in (dataset_dir / f"{slug}.jsonl").read_text().split("\n"):
            if line.strip():
                row = json.loads(line)
                key = f"{name}|{row['id']}"
                groups[(name, row["query_type"])].append((hashlib.sha256(key.encode()).hexdigest(), key))
    return sorted(k for g in groups.values() for _, k in sorted(g)[:2])


if __name__ == "__main__":
    ids = dev_ids()
    Path(__file__).with_name("dev_split.json").write_text(json.dumps(ids, indent=1))
    print(len(ids), "development questions")
