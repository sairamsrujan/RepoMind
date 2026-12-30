"""List run-2 verified answers that still need a manual verdict.

A run-2 answer whose text is identical to a run-1 draft already judged (in
analysis/adjudication.json or ablation/adjudication_rescore.json) inherits that
verdict, marked "reused": the same text against the same records gets the same
judgement. Everything else is printed as a list of keys still to judge.
Usage: python3 prefill_run2.py <source root>
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
target = root / "analysis/adjudication_run2.json"
adj2 = json.loads(target.read_text()) if target.exists() else {}
adj1 = json.loads((root / "analysis/adjudication.json").read_text())
adjr = json.loads((root / "ablation/adjudication_rescore.json").read_text())
run1 = {f"{r['project']}|{r['id']}": r for r in map(json.loads, (root / "e2e/run1/e2e.jsonl").read_text().splitlines())}
gpu_path = root / "e2e/run2_gpu_segment/e2e.jsonl"
gpu_rows = {f"{r['project']}|{r['id']}": r for r in map(json.loads, gpu_path.read_text().splitlines())} \
    if gpu_path.exists() else {}
gpu_adj_path = root / "analysis/adjudication_run2_gpu_segment.json"
gpu_adj = json.loads(gpu_adj_path.read_text()) if gpu_adj_path.exists() else {}
rescore = {}
for f in ("guard_rescore_large.jsonl", "guard_rescore_base.jsonl"):
    p = root / "ablation/out" / f
    if p.exists():
        for r in map(json.loads, p.read_text().splitlines()):
            rescore.setdefault(f"{r['project']}|{r['id']}", r["v2"]["text"])
todo = []
for r in map(json.loads, (root / "e2e/run2/e2e.jsonl").read_text().splitlines()):
    k = f"{r['project']}|{r['id']}"
    if r["mode"] != "accepted" or k in adj2:
        continue
    old = run1.get(k)
    if old and old["draft"].strip() == r["draft"].strip() and k in adj1:
        adj2[k] = dict(adj1[k], reused="run1")
    elif k in gpu_rows and k in gpu_adj and gpu_rows[k]["draft"].strip() == r["draft"].strip() \
            and gpu_rows[k]["mode"] == "accepted":
        adj2[k] = dict(gpu_adj[k], reused="run2-gpu-segment")
    elif k in adjr and adjr[k]["verdict"] in ("correct", "partly", "wrong") and \
            rescore.get(k, "").strip() == r["draft"].strip():
        adj2[k] = dict(verdict=adjr[k]["verdict"], note=adjr[k]["note"], reused="rescore")
    else:
        todo.append(k)
target.write_text(json.dumps(adj2, indent=1, ensure_ascii=False))
print(f"{len(adj2)} judged ({sum('reused' in v for v in adj2.values())} reused); {len(todo)} to judge")
(root / "analysis/run2_todo.json").write_text(json.dumps(todo))
