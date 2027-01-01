# Same-question comparison: protocol (fixed before any baseline was run)

Written 21 Dec 2026, before the two new baselines produced a single answer and
before any system was scored. The scores are reported as they come out,
whichever system they favour.

## Systems (all answer the same 250 questions: 215 answerable, 35 fictional premise)

| Name in paper | What it is | Source of answers |
|---|---|---|
| Plain LLM | Qwen2.5-7B-Instruct, no retrieval, asked the question directly | new run, `out/closedbook` |
| Standard RAG | dense retrieval only (Qwen3-Embedding, top 6), same generator and prompt as RepoMind, no reranker, no guard; every draft is shown | new run, `out/rag` |
| Baseline configuration | RepoMind's first configuration (MMR, base NLI); verified answers only | existing run 1 |
| RepoMind without guard | RepoMind's retrieval and generator; every draft is shown | existing run 2 drafts |
| RepoMind | the full system; verified answers only | existing run 2 |

Same generator (Qwen2.5-7B-Instruct via Ollama), temperature 0.1, max 1,024
tokens, same machine, models on the CPU.

## What counts as a shown answer

A generated text that the system displays and that does not decline. A text
declines if RepoMind's decline pattern (`query_pipeline.looks_like_declination`)
or the extra pattern in `judge.py` matches it (the extra pattern covers
"I don't know"-style wording a system without evidence uses). The same rule is
applied to every system. RepoMind's source excerpts and refusals are not
generated answers and are counted separately.

## Judge

MiniCheck-RoBERTa-Large (Tang et al., EMNLP 2024), a fact checker that no
compared system uses. Citations and Markdown code marks (`) are stripped from
every answer, the answer is
split into sentences (fewer than four words are skipped), and each sentence is
checked against every evidence record, cut the way MiniCheck's own code cuts
documents: whole sentences packed into chunks of at most 400 tokens, each fed as
one sequence `chunk</s>sentence`. A sentence is supported if the best chunk
gives a support probability of at least 0.5.

Amendment, 21 Dec 2026, before any system was scored: the first version of this
file said 300-word windows fed as a sentence pair. A sanity check on the two
examples in Fig. 2 showed that this input format differs from MiniCheck's
official code (github.com/Liyan06/MiniCheck, `minicheck/inference.py`), so the
judge now follows that code, and backticks are stripped because they lowered the
score of a supported sentence. Only the two Fig. 2 examples and five hand-written
test sentences had been scored. The rules below are now frozen.

Evidence for a sentence:
* primary: the labelled records of the question plus the real records the
  answer cites (any chunk of a cited record; a bare number is resolved to the
  one retrieved PR or issue with that number). A system that cites nothing is
  checked against the labelled records only.
* secondary: the labelled records only.

## Measures (answerable questions, n = 215)

1. Shown answers.
2. Supported answers: shown answers whose every sentence is supported.
3. Unsupported answers shown: shown answers with at least one unsupported sentence.
4. Precision: supported / shown.
5. Unsupported sentences shown, and their share of all shown sentences.
6. Invented citations: shown answers citing an identifier that was not among
   the passages given to the generator (systems with retrieval only).

## Measures (fictional-premise questions, n = 35)

7. Shown answers (answers that accept a feature that does not exist). Every one
   is listed in `out/fictional_answers.md` for the authors to read.

## Latency

Median seconds per question as logged by each run.

Amendment, 27 Dec 2026, after scoring: (1) `paired_tests.py` adds an exact
McNemar test of RepoMind against each other system, on "showed an unsupported
answer" and on "showed a supported answer". No score changed. (2) The logged time
of run 2 includes the guard, so Table V now gives RepoMind drafts the median of
total time minus guard time instead of the logged total.

Amendment, 31 Dec 2026, after scoring: (1) `paired_tests.py` adds the difference in
precision between RepoMind and each other system with a 95% bootstrap interval over the
215 questions. No score changed. (2) The baseline run was completed with its three missing
fictional-premise questions (see `e2e/run1/provenance.json`), so its fictional count is now
out of 35 instead of 32; none of the three was answered.

Amendment, 31 Dec 2026, after scoring: `coverage.py` ranks RepoMind's verified answers by the
entailment score of their weakest claim and reports precision at lower coverage. It is a
post-hoc analysis of logged scores, is named as such in the paper, and changed no setting.

Amendment, 1 Jan 2027, after scoring: `breakdown.py` splits the scored answers of the main run by
"begins with why" against the rest, by question category and by project, and gives the difference in
precision between the unguarded RepoMind drafts and standard RAG with its 95% bootstrap interval.
It was added because the overall numbers hide where RepoMind does not help: standard RAG is slightly
ahead on the 40 causal questions and in the Requests project, and the retrieval alone gives no clear
gain. The breakdown is post-hoc, is named as such in the paper, and changed no score or setting.
