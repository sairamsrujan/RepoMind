"""Score one RepoMind run with the comparison's fact checker, by the rules in comparison/PROTOCOL.md.

Two systems are read from the same run: every draft ("drafts", the guard switched off) and the
verified answers only ("repomind"). Run from the RepoMind root with PYTHONPATH=. and the .venv:
    HF_HUB_OFFLINE=1 python <this> <run folder with e2e.jsonl> <output name>
Writes robustness/<output name>_judged.jsonl and robustness/<output name>_summary.json. The summary
also counts the answerable questions with the same outcome (verified or not) as in e2e/run2.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "comparison"))
import judge as J  # noqa: E402


def main(run_dir, name):
    rows = J.load_jsonl(Path(run_dir) / "e2e.jsonl")
    records = J.load_records()
    checker = J.Judge.__new__(J.Judge)          # own cache, so the comparison's cache is not touched
    checker.tok = J.TOK
    checker.model = J.AutoModelForSequenceClassification.from_pretrained(J.JUDGE).eval()
    checker.cache_path = HERE / f"{name}_scores_cache.jsonl"
    checker.cache = {r["k"]: r["p"] for r in J.load_jsonl(checker.cache_path)} if checker.cache_path.exists() else {}
    checker.stream = checker.cache_path.open("a")
    judged = []
    for system in ("drafts", "repomind"):
        for r in rows:
            text = r["draft"] if system == "drafts" else (r["display"] if r["mode"] == "accepted" else None)
            shown = bool(text and text.strip()) and not J.declines(text)
            out = dict(system=system, project=r["project"], id=r["id"], type=r["type"], shown=shown,
                       invented=bool(r["invalid_citations"]) if shown else False, text=text)
            if shown and r["type"] != "unanswerable":
                gold = {g.split("#")[0] for g in r["gold"]}
                recs = records[r["project"]]
                evidence = J.evidence_windows(gold | J.cited_records(text, r["retrieved"], recs), recs)
                out["sentences"] = [dict(sentence=s, primary=max(checker.score([(w, s) for w in evidence]), default=0.0))
                                    for s in J.sentences(text)]
            judged.append(out)
        print(system, "scored", flush=True)
    (HERE / f"{name}_judged.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judged))
    summary = dict(rows=len(rows), generator=sorted({r["model"] for r in rows}))
    for system in ("drafts", "repomind"):
        ans = [j for j in judged if j["system"] == system and j["type"] != "unanswerable"]
        fic = [j for j in judged if j["system"] == system and j["type"] == "unanswerable"]
        shown = [j for j in ans if j["shown"]]
        ok = [j for j in shown if j["sentences"] and all(x["primary"] >= J.THRESHOLD for x in j["sentences"])]
        summary[system] = dict(answerable=len(ans), shown=len(shown), supported=len(ok), unsupported=len(shown) - len(ok),
                               precision=round(len(ok) / len(shown), 4) if shown else None,
                               invented_citation=sum(j["invented"] for j in shown),
                               fictional=len(fic), fictional_shown=sum(j["shown"] for j in fic))
    ans = [r for r in rows if r["type"] != "unanswerable"]
    summary["modes_answerable"] = {m: sum(r["mode"] == m for r in ans) for m in sorted({r["mode"] for r in rows})}
    summary["modes_fictional"] = {m: sum(r["mode"] == m for r in rows if r["type"] == "unanswerable") for m in sorted({r["mode"] for r in rows})}
    first = {(r["project"], r["id"]): r["mode"] == "accepted" for r in J.load_jsonl(HERE.parent / "e2e/run2/e2e.jsonl")}
    summary["same_outcome"] = sum((r["mode"] == "accepted") == first[(r["project"], r["id"])] for r in ans)
    (HERE / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
