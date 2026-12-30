"""Paired tests of RepoMind against each other system on the 215 answerable questions.

Reads out/judged.jsonl and writes out/paired_tests.json. For every question it
compares two outcomes: did the system show an unsupported answer, and did it show
a supported one. The p-value is the exact two-sided McNemar test, the same test
the paper uses for the end-to-end runs. Added after scoring (see PROTOCOL.md).

    python comparison/paired_tests.py      (from the source folder)
"""
import json
from collections import defaultdict
from math import comb
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main():
    res = defaultdict(dict)
    for line in (OUT / "judged.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["type"] == "unanswerable":
            continue
        shown = bool(r.get("shown"))
        supported = shown and all(s["primary"] >= 0.5 for s in r["sentences"])
        res[r["system"]][(r["project"], r["id"])] = {"supported": supported, "unsupported": shown and not supported}
    ours, out = res["repomind"], {}
    for name, other in res.items():
        if name == "repomind":
            continue
        assert set(other) == set(ours) and len(ours) == 215, name
        out[name] = {}
        for m in ("unsupported", "supported"):
            b = sum(other[k][m] and not ours[k][m] for k in ours)
            c = sum(ours[k][m] and not other[k][m] for k in ours)
            out[name][m] = {"only_other": b, "only_repomind": c, "p_mcnemar_exact": mcnemar(b, c)}
    (OUT / "paired_tests.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
