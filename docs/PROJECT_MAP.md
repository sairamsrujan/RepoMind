# RepoMind project walkthrough

RepoMind helps a developer ask why a public GitHub repository changed. It
searches commits, pull requests, issues, reviews, and releases, then checks
whether the cited evidence supports the generated answer.

## What to show a guide

1. Open [the architecture diagram](diagrams/architecture.svg) and explain the two flows. Indexing prepares a repository's history once. Question answering searches the saved index and verifies the answer.
2. Follow [the launch guide](../HOW_TO_RUN.md). Use a prepared repository and show a cited answer. Open one source link, then demonstrate how RepoMind responds when it lacks enough evidence.
3. Use [the validation report](PROJECT_AUDIT.md) and [evaluation results](../results/README.md) to explain what was measured and where the evidence is limited.
4. Open [the study data](paper/ieee-conference/source/README.md) for the measurements behind the December 2026 comparison.

## Where to find the code

| Area | Files and folders | What they do |
|---|---|---|
| Application | [`app.py`](../app.py), [`scripts/start.py`](../scripts/start.py) | Show the Streamlit interface and start the app with the required models |
| Settings and providers | [`config.py`](../config.py), [`providers.py`](../providers.py), [`requirements.txt`](../requirements.txt), [`.env.example`](../.env.example) | Define settings, model provider selection, dependencies, and example environment variables |
| Repository preparation | [`jobs/`](../jobs/), [`ingest/`](../ingest/), [`process/`](../process/), [`index/`](../index/) | Fetch GitHub history, chunk and link records, and build search indexes |
| Repository state | [`core/`](../core/) | Resolve repository identities and track saved indexes and their state |
| Question answering | [`query_pipeline.py`](../query_pipeline.py), [`retrieval/`](../retrieval/), [`generation/`](../generation/), [`guard/`](../guard/) | Retrieve evidence, draft a cited answer, validate citations, and check claim support |
| Tests and evaluation | [`tests/`](../tests/), [`eval/`](../eval/), [`scripts/`](../scripts/), [`results/`](../results/) | Run tests and benchmark questions, operate the app, and inspect saved evaluation evidence |
| Documentation | [`docs/`](README.md) | Read design decisions, see diagrams and screenshots, and find the study data |

## Local working files

On a machine where RepoMind has been set up, `.venv/` holds Python packages,
`.env` holds local settings, `repositories/` holds saved indexes, and
`data/metrics/` holds query diagnostics written by [`telemetry.py`](../telemetry.py).
The optional `wheelhouse/` supports offline installation. The `_local/`
folder holds personal working files and launcher logs. These local files
support development and demos and are excluded from Git.
