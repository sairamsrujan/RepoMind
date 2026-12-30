# Contributing and maintenance

## Development

Follow [setup](../HOW_TO_RUN.md), then run:

```bash
python -m pytest -m "not integration"
python scripts/audit_project.py
git diff --check
```

For local integration coverage:

```bash
GENERATION_PROVIDER=ollama JUDGE_CHAIN=ollama:qwen2.5:7b-instruct \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest --integration -rs
```

Read skip reasons: cached corpus tests require an indexed `acme/widgets` fixture;
model tests require Ollama and cached cross-encoders. Never report skipped paths
as passed. Changes to query behavior should also pass the demo checker on a
supported question and a fabricated premise.

## Layout

| Area | Responsibility |
|---|---|
| `core/` | Repository identity, filesystem context, manifests, registry |
| `ingest/`, `jobs/` | GitHub downloads, checkpoints, background jobs and locks |
| `process/`, `index/` | Chunks, relationship graph, embeddings, dense/sparse indexes |
| `retrieval/`, `generation/`, `guard/` | Query evidence, answer generation, verification |
| `eval/`, `tests/`, `scripts/` | Evaluation, regression coverage, operational checks |
| `docs/`, `results/` | User/contributor documentation and evaluation evidence |

## Maintenance rules

- Keep secrets in ignored `.env`; commit only placeholders in `.env.example`.
- Keep indexes, model weights, wheelhouse files, logs, and personal notes out of Git.
- Preserve evidence-based refusal. Do not lower verification thresholds to make
  a demo pass, or credit rejected-draft citations to a displayed refusal.
- Keep live modules independent of `eval/` and `scripts/`.
- Run one model-heavy job at a time on a 16 GB machine.
- Use a new output directory after changing evaluation inputs. Never relabel
  old results as current measurements.
- Test dependency/model changes explicitly. An embedding change requires
  rebuilding indexes; preserve valuable snapshots before rebuilding.
- Update diagram labels and screenshots when the behavior they describe changes.

Submit focused changes with the problem, resulting behavior, and test evidence.
The CI workflow covers deterministic tests and structural checks; local model
validation remains a separate acceptance step.
