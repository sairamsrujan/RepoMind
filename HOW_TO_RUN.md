# Setup and operation

## Install

Use Python 3.11 and install [Ollama](https://ollama.com/). The reference machine
is macOS Apple Silicon with 16 GB RAM; run one model-heavy job at a time.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5:7b-instruct
```

Start Ollama (`open -a Ollama` on macOS, or `ollama serve` where appropriate).
Set `GITHUB_TOKEN` in `.env` for authenticated GitHub access. Use a token permitted
to read the target public repository; the PR/review fetcher requires GraphQL
authentication. Without a token, REST ingestion is rate-limited and PR ingestion
is unavailable. Never commit `.env`.

The first query downloads the reranker and NLI models from Hugging Face. For
later offline use, keep those caches and both Ollama model tags available.
The [restore guide](docs/ENVIRONMENT.md) explains compatible offline backups.

## Start and use the application

```bash
.venv/bin/python scripts/start.py
```

Open [localhost:8501](http://localhost:8501). The launcher starts a local Ollama
service when needed and checks the exact model tags before starting Streamlit.
It does not download models automatically. Existing API generation settings in
`.env` are preserved. Add `--local` only when you want local generation instead.
Keep the terminal running while using the app. Use `--port 8502` to select another port.

1. Enter a public GitHub URL or `owner/name`, select a lookback window, and click
   **Index / Open**. Indexing runs in a separate process; progress appears in the UI.
2. Select an existing repository in the sidebar to reuse its index.
3. Ask a question about records within the displayed coverage window.
4. Read the answer and inspect its citations. A neutral NLI result can show exact
   source excerpts instead of the rejected explanation. Unsafe drafts produce a
   refusal; neither outcome proves the premise never existed.
5. Expand the relationship graph or evaluation panel as needed. Supported answers
   can be exported to Markdown. Recent questions are kept in the browser session.

Stop the application with `Ctrl+C` in its terminal. A new clone has no downloaded
indexes. The synthetic `acme/widgets` corpus used during development is a local
fixture, not a public repository to fetch from GitHub.

## Index lifecycle

A ready index is reusable when its schema, embedding model and chunker version
match the application, and its stored embedding dimension is valid. Reopening
reuses its existing snapshot; changing the Months field alone does not refresh it.

An interrupted download resumes from saved pages/cursors using its original
coverage window. Re-enter the same repository after the failed process ends.
Partial ingestion can produce a usable index with warnings; read those warnings.

To fetch a new snapshot, preserve any needed local data, wait for ingestion to
finish, then use the sidebar's delete control and confirm the selected repository.
Index it again with the desired window. Deletion removes that local snapshot;
it does not modify the remote GitHub repository. Active ingestion blocks deletion.

## Local and optional hosted models

Local operation:

```dotenv
GENERATION_PROVIDER=ollama
JUDGE_CHAIN=ollama:qwen2.5:7b-instruct
```

Optional hosted generation uses an OpenAI-compatible endpoint:

```dotenv
GENERATION_PROVIDER=api
GENERATION_API_BASE_URL=https://your-provider.example/v1
GENERATION_API_MODEL=your-available-model-id
GENERATION_API_KEY=your-private-key
GENERATION_API_FALLBACK=true
```

Use your provider's actual endpoint, available model, and account terms. An API
key does not imply free inference. Questions and retrieved evidence are sent to
that provider. A failure can trigger another configured model or local fallback;
the interface reports the model used. The app tries `GENERATION_CHAIN` cloud
alternatives before a single local fallback, skips missing keys and duplicate
models, and uses a 20-second interactive timeout plus a 30-second alternative
provider budget by default. Set named-provider keys such as `OPENROUTER_API_KEY`
for those alternatives. Local fallback still requires Ollama.

Judge dispatch uses `JUDGE_CHAIN`; `JUDGE_PROVIDER` alone does not select the
runtime judge. Inventory checks (`python scripts/check_providers.py`) do not
validate inference, quotas, or model quality. See `.env.example` for optional flags.

## Verification

```bash
python -m pip check
python -m pytest -m "not integration"
python scripts/audit_project.py

GENERATION_PROVIDER=ollama JUDGE_CHAIN=ollama:qwen2.5:7b-instruct \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest --integration -rs

GENERATION_PROVIDER=ollama python scripts/demo_check.py \
  --repo owner/name --question "A question supported by this index"
```

Integration checks require local models; some also require the saved synthetic
fixture. Read skip reasons. A passing demo check validates its selected questions,
not every possible question. `scripts/smoke_test.py` checks the wider environment,
model caches, token health, saved indexes, and a bounded answer test.

## Evaluation

```bash
# Full local evaluation: all datasets and the two-repository ablation
bash scripts/run_full_evaluation.sh all results/my-new-run

# One repository
GENERATION_PROVIDER=ollama JUDGE_CHAIN=ollama:qwen2.5:7b-instruct \
  python -m eval.run --repo pallets/click \
  --dataset eval/datasets/pallets_click.jsonl --out results/my-click-run

# Application query timing logs
python scripts/summarise_metrics.py
```

The full script needs all five benchmark repositories and the synthetic fixture
indexed. It may take hours on a laptop. Use the single-repository command when
those corpora are unavailable. Run only one heavy evaluation or demo at a time.

Resume with the same output path only when code, corpus, settings and selected
questions are unchanged. A mismatch requires a new directory. The script uses
local generation and local judging, so judge scores are not independent evidence.

## Troubleshooting

| Symptom | Action |
|---|---|
| Cannot reach Ollama | Start the service and check `OLLAMA_HOST`. |
| Model not found | Pull the exact model tag shown in the error. |
| First query is slow | Allow initial model downloads/loading; later queries may still take tens of seconds. |
| PRs/reviews missing | Check GitHub token access and ingestion warnings. |
| Provider unavailable | Check its model inventory and quota; verify local fallback prerequisites. |
| Answerable question refused | Inspect evidence and citation support; try a narrower question. Do not disable verification. |
| Index marked stale | Preserve the snapshot, then rebuild with the configured embedding model. |
| Memory pressure | Stop other heavy jobs; keep cross-encoders on CPU. |
| Port 8501 in use | Reuse the existing app or stop its own terminal process. |

See [validation](docs/PROJECT_AUDIT.md) for measured behavior and known boundaries.
