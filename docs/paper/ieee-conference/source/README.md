# Study data and analysis

The benchmark runs, measurements and analysis scripts behind the RepoMind paper. The results
reported in the paper are read from the files below. The 250 benchmark questions are in
[`eval/datasets/`](../../../../eval/datasets/) (one file of 50 per project).

Left out of the public repository: the paper text, the page generator for the authors' own check of
the answers, and run logs that contain local file paths. Developers' personal email addresses,
quoted from public commits, are replaced by `[email removed]`.

Naming: the paper calls the first configuration the **baseline** and the released
system **RepoMind**. The files keep their original names: `run1`, `v1` = baseline;
`run2`, `v2` = RepoMind.

| Folder | Contents |
|---|---|
| `study/` | The 2 December first-stage retrieval study: `measurements/rankings.jsonl` holds the top-6 passages of BM25, dense and RRF for the 215 answerable questions, with input hashes in `provenance.json` |
| `e2e/` | `e2e_study.py` and the two end-to-end runs. `run1/` (17 Dec, first version v1): all 250 questions; a server stop cut off the last three, which were completed on 31 Dec with the archived code (see `run1/provenance.json`). `run2/` (18 Dec, revised version v2): all 250, all on the CPU; `run2_gpu_segment/` keeps the first 86 rows from an abandoned GPU attempt (see `run2/provenance.json`). One JSON line per question with the draft, displayed text, citations, per-claim NLI scores, final six passages and timings; `provenance.json` has the source-file hashes and settings |
| `ablation/` | The development/test split (`split.py`, `dev_split.json`), the second-stage cache and its scoring (`cache_candidates.py` → `out/candidates_cpu.jsonl`, `score_retrieval.py`; `out/candidates_mps.jsonl` is an earlier GPU copy not used in the paper), the guard re-check of the run-1 drafts (`guard_rescore.py` → `out/guard_rescore_base.jsonl` and `out/guard_rescore_large_cpu.jsonl`; `guard_rescore_large.jsonl` is an earlier GPU copy not used in the paper), the GPU/CPU check that exposed the faulty GPU reranker (`device_check.py`, partial log in `out/device_check_partial.log`), `summarize.py` → `ablation_summary.json`, AI-given labels for drafts first verified by a guard variant (`adjudication_rescore.json`), and `v1_code/`, an exact copy of the code that produced run 1 |
| `analysis/` | `retrieval_stats.*` (RQ1), `e2e_stats.py` → `e2e_stats.json` (run 1) and `e2e_stats_run2.json`, `diagnose_run1.py` → `diagnosis_run1.json` (RQ2), `compare_runs.py` → `compare_runs.json` (paired tests), answer labels `adjudication.json` (run 1) and `adjudication_run2.json` (run 2), given by an AI assistant in two passes: `ai_draft_verdicts.json` holds the first, `verdict_second_pass.json` the second and how the 13 differences were settled, and `adjudication_run2_gpu_segment.json` (the archived GPU rows), `prefill_run2.py` (reuses a verdict only for word-for-word identical drafts), `sample_check.json` (one author's blind check of 30 randomly drawn RepoMind answers, compared with the labels and the fact checker by `comparison/read_sample.py`), `question_author.py` → `question_author.json` (verified answers on the FastAPI and Click questions, which the generator itself phrased, against the rest), `review_sheet.py` |
| `figures/` | Figure scripts and the PNGs used in the paper: `fig1_pipeline.py` (pipeline), `fig2_recall.py` (recall by category), `fig3_example.py` (one verified answer and one withheld draft, quoted from `e2e/run2/e2e.jsonl`; run from the project root) |
| `comparison/` | The same-question comparison (Section VI of the paper). `PROTOCOL.md` fixes the systems, the judge and the measures before scoring; `baselines.py` runs the plain LLM (`out/closedbook/`) and standard RAG (`out/rag/`) on all 250 questions; `judge.py` scores all five systems with MiniCheck-RoBERTa-Large → `out/judged.jsonl`, `out/comparison_summary.json`, and `out/fictional_answers.md` (every fictional-premise answer shown, for the authors to read); `judge_vs_labels.py` compares the judge with the answer labels → `out/judge_vs_labels.md` and `.json` (the paper reads the `.json`); `paired_tests.py` → `out/paired_tests.json` (paired tests and the precision differences with bootstrap intervals); `coverage.py` → `out/coverage.json` (post-hoc precision of RepoMind at lower coverage); `breakdown.py` → `out/breakdown.json` (post-hoc: where RepoMind is and is not better than standard RAG) |
| `robustness/` | Repeated RepoMind run and a run with a second generator: `PROTOCOL.md` was written before either run; `score_run.py` scores a run with the comparison's fact checker; `extra_measures.py`, added afterwards, gives the interval of the guard's effect and the answer lengths; `repeat_check.py` shows that the repeated run differs from the first only in the sampled drafts; `llama3_run/` and `repeat_run/` hold the logs |

## Recompute the statistics

From this folder (Python 3; no extra packages):

```bash
python3 analysis/retrieval_stats.py .
python3 analysis/e2e_stats.py . run1
python3 analysis/e2e_stats.py . run2
python3 analysis/compare_runs.py .
python3 comparison/paired_tests.py
python3 comparison/coverage.py
python3 comparison/breakdown.py
```

The comparison needs the RepoMind environment, Ollama and the cached MiniCheck
model. From the project root:

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1 GENERATION_PROVIDER=ollama GENERATION_MODEL=qwen2.5:7b-instruct TORCH_DEVICE=cpu
.venv/bin/python docs/paper/ieee-conference/source/comparison/baselines.py closedbook
.venv/bin/python docs/paper/ieee-conference/source/comparison/baselines.py rag
.venv/bin/python docs/paper/ieee-conference/source/comparison/judge.py
.venv/bin/python docs/paper/ieee-conference/source/comparison/judge_vs_labels.py
```

`analysis/diagnose_run1.py` and `ablation/summarize.py` need the RepoMind
environment (run them from the project root with `PYTHONPATH=.`, see their
docstrings); their outputs are committed here.

## Re-running the experiments

The end-to-end runs need the RepoMind project environment, the five indexed
repositories, local Ollama with `qwen3-embedding:0.6b` and `qwen2.5:7b-instruct`,
and the cached reranker and NLI models. From the project root:

```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 GENERATION_PROVIDER=ollama GENERATION_MODEL=qwen2.5:7b-instruct \
ENABLE_GRAPH_EXPANSION=false ENABLE_ADAPTIVE_RETRY=false ENABLE_METRICS_LOGGING=false \
.venv/bin/python docs/paper/ieee-conference/source/e2e/e2e_study.py <new-output-dir> [all|dev|test]
```

The current project code is v2. To reproduce run 1, copy the files in
`ablation/v1_code/` over the project files (or set `ENABLE_MMR=true`,
`NLI_MODEL=cross-encoder/nli-deberta-v3-base`, `NLI_WINDOW_CHARS=0` and
`NLI_INHERIT_LINE_CITATIONS=false`; the citation rewriting and the extra decline
phrases have no switch). Generation is sampled, so a new run can differ slightly
from the archived one. Leave `TORCH_DEVICE` at its default (`cpu`): the GPU
backend returned inconsistent reranker orders and then crashed during run 2 (see `e2e/run2/provenance.json`).
