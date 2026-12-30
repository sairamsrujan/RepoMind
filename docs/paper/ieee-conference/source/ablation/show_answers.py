"""Print answers with the full text of every passage they cite, for manual checking.

Usage (RepoMind root, PYTHONPATH=.):
  python <this> rescore <rescore.jsonl> <variant> [ids-file]   # answers passing <variant>
  python <this> run <e2e.jsonl> [accepted|<mode>] [ids-file]     # answers of an e2e run
An ids-file (JSON list of "project|id") restricts the output.
"""
import json
import re
import sys
from pathlib import Path

from core.context import RepositoryContext
from core.repo_url import parse_repo_url

_CACHE = {}


def chunks_of(project):
    if project not in _CACHE:
        ctx = RepositoryContext.for_ref(parse_repo_url(project))
        _CACHE[project] = {c["chunk_id"]: c for c in (json.loads(l) for l in
                           ctx.chunks_path.read_text().split("\n") if l.strip())}
        slug = ctx.slug
        _CACHE[project, "q"] = {r["id"]: r for r in (json.loads(l) for l in
                                Path(f"eval/datasets/{slug}.jsonl").read_text().split("\n") if l.strip())}
    return _CACHE[project]


def show(project, qid, text, claims, retrieved):
    chunks = chunks_of(project)
    q = _CACHE[project, "q"][qid]
    print("=" * 100)
    print(f"{project} {qid} [{q['query_type']}]")
    print("Q:", q["question"])
    print("REF ANSWER:", q.get("ground_truth", ""))
    print("LABELS:", q["evidence"])
    print("ANSWER:", text.replace("\n", " "))
    for c in claims:
        print(f"  - {c['status']:11s} {c['entailment']:.3f}{' (inherited)' if c.get('inherited') else ''} | {c['claim'][:200]}")
    cited = []
    for c in claims:
        for cid in c["citations"]:
            for rid in retrieved:
                if rid == cid or (("#" not in cid) and rid.split("#")[0] == cid.split("#")[0]) or \
                        (cid.startswith("commit_") and rid.startswith(cid[:14])):
                    if rid not in cited:
                        cited.append(rid)
    for rid in cited:
        body = re.sub(r"\s+", " ", chunks[rid]["text"])
        print(f"  >> [{rid}] {body[:2500]}")


def main(kind, path, arg=None, ids_file=None):
    keep = set(json.loads(Path(ids_file).read_text())) if ids_file else None
    for line in Path(path).read_text().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        key = f"{r['project']}|{r['id']}"
        if keep is not None and key not in keep:
            continue
        if kind == "rescore":
            v = r[arg]
            if not v["passed"] or r["v1_mode"] == "accepted":
                continue
            run1 = {json.loads(l)["id"] + json.loads(l)["project"]: json.loads(l) for l in
                    Path("docs/paper/ieee-conference/source/e2e/run1/e2e.jsonl").read_text().splitlines()}
            show(r["project"], r["id"], v["text"], v["claims"], run1[r["id"] + r["project"]]["retrieved"])
        else:
            if r["mode"] != (arg or "accepted"):
                continue
            show(r["project"], r["id"], r["draft"], r["claims"], r["retrieved"])


if __name__ == "__main__":
    main(*sys.argv[1:])
