# Evaluation artifacts

The top-level `eval-*`, `abstention-*`, `ablation-multi`, and `failure_gallery.md`
artifacts are **historical**. They predate corrections to guard enforcement,
claim acceptance, citation accounting, and ablation isolation. Preserve them for
traceability; do not cite their scores as current performance.

Fresh validation outputs are stored under `validation-2026-09-27/`. A completed
run contains `results.json` and `report.txt`; an interrupted checkpoint alone
is not a result. See [the validation report](../docs/PROJECT_AUDIT.md) for completed
coverage and interpretation.

Current run metadata binds code, configuration, dataset, corpus and graph hashes,
index coverage, and the base Git revision. Source hashes identify uncommitted
code precisely. Results record the actual generation and judge model, including
fallback. Raw rows are the source for summary statistics.

The full local evaluation uses the answerer as its judge. Its faithfulness and
relevancy scores are diagnostic and may contain self-preference bias. Automated
checks of dataset structure/evidence IDs are not human validation of the answers
or proof that an unanswerable premise is absent from all repository history.

Run fresh evaluations with:

```bash
bash scripts/run_full_evaluation.sh all results/my-new-run
```

Reuse that output root only to resume identical inputs. Historical outputs must
not be reused as checkpoints. Keep runtime logs and judge caches out of Git.
