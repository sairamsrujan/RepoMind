"""Score every compared system with one independent judge (see PROTOCOL.md).

Run from the RepoMind root with PYTHONPATH=. and the project's .venv, after
baselines.py has finished both systems:
    HF_HUB_OFFLINE=1 python docs/paper/ieee-conference/source/comparison/judge.py
Writes out/scores_cache.jsonl (resumable), out/judged.jsonl,
out/comparison_summary.json and out/fictional_answers.md.
"""
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import torch
torch.set_num_threads(4)  # leave cores free for the generator running alongside
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from generation.answerer import extract_citations
from query_pipeline import looks_like_declination

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
OUT = HERE / "out"
JUDGE = "lytang/MiniCheck-RoBERTa-Large"
THRESHOLD = 0.5
CHUNK_TOKENS, MIN_WORDS = 400, 4   # MiniCheck's default chunk size for roberta-large
SLUG = {"fastapi/fastapi": "fastapi_fastapi", "pallets/click": "pallets_click", "psf/black": "psf_black",
        "psf/requests": "psf_requests", "pydantic/pydantic": "pydantic_pydantic"}

# Wording a system without evidence uses to say it does not know (applied to every system).
EXTRA_DECLINE = re.compile(
    r"\b(?:I\s+(?:do\s+not|don't|cannot|can't)\s+(?:know|have|find|provide|determine|confirm)|"
    r"I(?:'m|\s+am)\s+(?:not\s+(?:sure|aware)|unable)|not\s+aware\s+of|"
    r"(?:there\s+is|there's)\s+no\s+(?:record|mention|information|evidence|indication)|"
    r"no\s+(?:specific\s+)?(?:information|record|mention)\s+(?:about|of|on|regarding)|"
    r"(?:does|did)\s+not\s+(?:exist|appear\s+to\s+exist))", re.IGNORECASE)
CITE = re.compile(r"\s*\[[^\[\]]{1,80}\]")


def declines(text):
    return looks_like_declination(text) or bool(EXTRA_DECLINE.search(text or ""))


def sentences(text):
    text = CITE.sub("", text or "").replace("`", "")
    parts = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        parts += re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(])", line)
    return [p.strip() for p in parts if len(p.split()) >= MIN_WORDS]


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]


def load_records():
    """chunk text grouped by record id (the part before '#'), per project."""
    recs = {}
    for name, slug in SLUG.items():
        by = {}
        path = Path("repositories") / slug / "chunks" / "chunks.jsonl"
        for c in load_jsonl(path):
            by.setdefault(c["chunk_id"].split("#")[0], []).append(c.get("text", "") or "")
        recs[name] = by
    return recs


TOK = AutoTokenizer.from_pretrained(JUDGE)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(\[])")


def windows(text):
    """MiniCheck's chunking: whole sentences packed into chunks of at most 400 tokens.
    (nltk's sentence splitter is replaced by a regex; a sentence over 400 tokens is cut by words.)"""
    pieces = []
    for block in (text or "").split("\n"):
        for sent in SENT.split(block.strip()):
            words = sent.split()
            while words:
                part, words = words[:250], words[250:]
                pieces.append(" ".join(part))
    out, cur, n = [], [], 0
    for piece in pieces:
        k = len(TOK(piece, add_special_tokens=False)["input_ids"])
        if cur and n + k > CHUNK_TOKENS:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(piece)
        n += k
    if cur:
        out.append(" ".join(cur))
    return [c for c in out if c.strip()]


def cited_records(text, retrieved, records):
    """Base ids of real records the answer cites; a bare number resolves to the one retrieved PR/issue."""
    bases = set()
    retrieved_bases = {r.split("#")[0] for r in retrieved}
    for cid in extract_citations(text or ""):
        base = cid.split("#")[0]
        if base in records:
            bases.add(base)
        elif base.isdigit():
            hits = [b for b in retrieved_bases if b in (f"pr_{base}", f"issue_{base}")]
            if len(hits) == 1:
                bases.add(hits[0])
    return bases


def systems():
    """(system, rows) with one row per question: text shown (or None) plus citations context."""
    run1 = load_jsonl(SRC / "e2e/run1/e2e.jsonl")
    run2 = load_jsonl(SRC / "e2e/run2/e2e.jsonl")
    closed = load_jsonl(OUT / "closedbook/answers.jsonl")
    rag_path = OUT / "rag/answers.jsonl"
    rag = load_jsonl(rag_path) if rag_path.exists() else []  # scored again once the run is complete
    pick = lambda r, text, retrieved, invalid, ms: dict(  # noqa: E731
        project=r["project"], id=r["id"], type=r["type"], gold=r["gold"], text=text,
        retrieved=retrieved, invalid=invalid, ms=ms)
    return {
        "plain_llm": [pick(r, r["answer"], [], [], r["total_ms"]) for r in closed],
        "standard_rag": [pick(r, r["answer"], r["retrieved"], r["invalid_citations"], r["total_ms"]) for r in rag],
        "baseline": [pick(r, r["display"] if r["mode"] == "accepted" else None, r["retrieved"],
                          r["invalid_citations"], r["total_ms"]) for r in run1],
        "repomind_no_guard": [pick(r, r["draft"], r["retrieved"], r["invalid_citations"], r["total_ms"])
                              for r in run2],
        "repomind": [pick(r, r["display"] if r["mode"] == "accepted" else None, r["retrieved"],
                          r["invalid_citations"], r["total_ms"]) for r in run2],
    }, {"baseline": run1, "repomind": run2}


class Judge:
    def __init__(self):
        self.tok = TOK
        self.model = AutoModelForSequenceClassification.from_pretrained(JUDGE).eval()
        self.cache_path = OUT / "scores_cache.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for row in load_jsonl(self.cache_path):
                self.cache[row["k"]] = row["p"]
        self.stream = self.cache_path.open("a")

    @staticmethod
    def key(doc, claim):
        return hashlib.sha1((doc + "\x00" + claim).encode()).hexdigest()

    def score(self, pairs):
        todo = [(d, c) for d, c in dict.fromkeys(pairs) if self.key(d, c) not in self.cache]
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            # MiniCheck's input format: one sequence, "chunk</s>claim"
            enc = self.tok([d + self.tok.eos_token + c for d, c in batch], truncation=True,
                           max_length=512, padding=True, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1)[:, 1].tolist()
            for (d, c), p in zip(batch, probs):
                k = self.key(d, c)
                self.cache[k] = round(p, 5)
                self.stream.write(json.dumps({"k": k, "p": self.cache[k]}) + "\n")
            self.stream.flush()
        return [self.cache[self.key(d, c)] for d, c in pairs]


def evidence_windows(base_ids, records):
    out = []
    for b in sorted(base_ids):
        for text in records.get(b, []):
            out += windows(text)
    return out


def main():
    records = load_records()
    data, raw_runs = systems()
    judge = Judge()
    judged = []
    for system, rows in data.items():
        for n, r in enumerate(rows):
            text = r["text"]
            shown = bool(text and text.strip()) and not declines(text)
            out = dict(system=system, project=r["project"], id=r["id"], type=r["type"], shown=shown,
                       invented=bool(r["invalid"]) if shown else False, ms=r["ms"], text=text)
            if shown and r["type"] != "unanswerable":
                gold = {g.split("#")[0] for g in r["gold"]}
                recs = records[r["project"]]
                cited = cited_records(text, r["retrieved"], recs)
                prim = evidence_windows(gold | cited, recs)
                sec = evidence_windows(gold, recs)
                sents = sentences(text)
                res = []
                for s in sents:
                    p1 = max(judge.score([(w, s) for w in prim]), default=0.0)
                    p2 = max(judge.score([(w, s) for w in sec]), default=0.0)
                    res.append(dict(sentence=s, primary=p1, secondary=p2))
                out.update(sentences=res, cited=sorted(cited))
            judged.append(out)
            if n % 25 == 0:
                print(system, n, len(judge.cache), flush=True)
    (OUT / "judged.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judged))
    summarise(judged)


def summarise(judged):
    summary = {}
    for system in dict.fromkeys(j["system"] for j in judged):
        rows = [j for j in judged if j["system"] == system]
        ans = [j for j in rows if j["type"] != "unanswerable"]
        fic = [j for j in rows if j["type"] == "unanswerable"]
        shown = [j for j in ans if j["shown"]]
        s = dict(answerable=len(ans), shown=len(shown),
                 invented_citation=sum(j["invented"] for j in shown),
                 fictional=len(fic), fictional_shown=sum(j["shown"] for j in fic),
                 median_s=round(statistics.median(j["ms"] for j in rows) / 1000, 1))
        for ev in ("primary", "secondary"):
            ok = [j for j in shown if j["sentences"] and all(x[ev] >= THRESHOLD for x in j["sentences"])]
            sents = [x for j in shown for x in j["sentences"]]
            bad = [x for x in sents if x[ev] < THRESHOLD]
            s[ev] = dict(supported=len(ok), unsupported_shown=len(shown) - len(ok),
                         precision=round(len(ok) / len(shown), 3) if shown else None,
                         sentences=len(sents), unsupported_sentences=len(bad),
                         unsupported_sentence_share=round(len(bad) / len(sents), 3) if sents else None)
        summary[system] = s
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Fictional-premise questions answered as if the feature existed\n",
             "Every shown answer below accepts a premise that the benchmark built to be false. "
             "Authors: read each one and mark it if it is really a refusal.\n"]
    for system in summary:
        fic = [j for j in judged if j["system"] == system and j["type"] == "unanswerable" and j["shown"]]
        lines.append(f"\n## {system} ({len(fic)} of {summary[system]['fictional']})\n")
        for j in fic:
            lines.append(f"- **{j['project']} {j['id']}**: {(j['text'] or '').strip()[:600]}\n")
    (OUT / "fictional_answers.md").write_text("".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary-only"]:
        summarise(load_jsonl(OUT / "judged.jsonl"))
    else:
        main()
