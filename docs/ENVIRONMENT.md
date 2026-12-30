# Environment and restore

The reference environment is Python 3.11 on macOS Apple Silicon. Direct package
versions are pinned in `requirements.txt`; transitive dependencies and model
weights are not fully hash-locked. Version pins do not guarantee future package
availability or identical model output.

## Required local resources

- Ollama, with `qwen3-embedding:0.6b` and `qwen2.5:7b-instruct`.
- Hugging Face model caches for `BAAI/bge-reranker-v2-m3` and
  `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (the NLI guard;
  `NLI_MODEL=cross-encoder/nli-deberta-v3-base` selects the lighter earlier model).
- Optional fallback reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- The local `repositories/` directory if preserving existing snapshots.

Allow several GB for models, dependencies and indexes. Run one heavy job at a
time. `TORCH_DEVICE=cpu` is the supported reference default; earlier MPS runs
were unstable.

## Check before a demonstration

```bash
python -m pip check
python scripts/smoke_test.py
python scripts/demo_check.py --repo owner/name --question "Your supported question"
```

For fully local checks, set `GENERATION_PROVIDER=ollama` and
`JUDGE_CHAIN=ollama:qwen2.5:7b-instruct`. Set `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` after model downloads to verify cache availability.

`python scripts/check_providers.py` queries provider inventories. A listed model
is not proof of successful inference, quota, or free usage. Verify account terms
before invoking hosted models. Never print API keys in diagnostic reports.

## Offline backup and restore

`bash scripts/freeze_environment.sh` downloads Python wheels, copies the cached
cross-encoder directories to ignored `wheelhouse/hf_cache/`, and refreshes the
snapshot below. Ollama's models need a separate backup. Wheels are platform and
Python-version specific; a macOS wheelhouse cannot restore a Linux environment.

To restore on a compatible machine:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
mkdir -p ~/.cache/huggingface/hub
cp -R wheelhouse/hf_cache/models--* ~/.cache/huggingface/hub/
python -m pip check
```

Restore Ollama and its model data using its supported installation/storage
procedure. Restore `.env` privately or create it from `.env.example`. Copy saved
indexes only from a trusted source: the local BM25 payload uses Python pickle.
Then run the local checks above before relying on the restored installation.

## Known operational boundaries

Provider model IDs and quotas can change. A token-expiration header being absent
is not a lifetime validity guarantee. Model tags are mutable; keep known-working
backups. Index rebuilds are not transactionally swapped as a whole, so preserve
important snapshots before rebuilding.

<!-- SNAPSHOT:BEGIN -->
## Snapshot

See [the validation report](PROJECT_AUDIT.md) for the current tested environment.
Generate a detailed local snapshot with the freeze script when needed.
<!-- SNAPSHOT:END -->
