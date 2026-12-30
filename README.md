<div align="center">

# RepoMind

**Explore why a GitHub repository changed—with cited evidence.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

[Project walkthrough](docs/PROJECT_MAP.md) · [Run RepoMind](HOW_TO_RUN.md) ·
[Study data](docs/paper/ieee-conference/source/README.md)

RepoMind is a local Streamlit application for exploring public GitHub **repository
history**: commits, pull requests, issues, reviews, and releases. It combines
semantic and keyword retrieval, generates answers with source citations, and
checks those answers before displaying them. If NLI cannot verify a cited
explanation, it can show verbatim source excerpts instead. Contradictions,
fabricated citations, and answers without citations produce a refusal.

It does not analyze a repository's complete source tree or AST. Its verification
checks reduce unsupported answers; they do not guarantee factual correctness.

## Features

- **Repository history ingestion:** GitHub REST and GraphQL, checkpointed downloads,
  background indexing, and a separate index for each repository.
- **Hybrid retrieval:** Chroma vector search and BM25, reciprocal rank fusion,
  and cross-encoder reranking of the fused top 20 (MMR diversification is
  optional; see `ENABLE_MMR`).
- **Cited answers:** inline links to the GitHub records used as evidence.
- **Two-stage verification:** deterministic citation validation followed by
  claim-level natural language inference (NLI). Rejected drafts are withheld.
- **Bounded recovery:** one retry with wider retrieval and verification feedback; optional graph
  expansion and side-by-side queries across repositories.
- **API or local generation:** configured API model, named provider alternatives,
  then local Ollama fallback. Embeddings, reranker, and NLI run locally.
- **Evaluation tools:** retrieval and citation metrics, answer/refusal rates,
  model-judged diagnostics, ablations, and recorded run provenance.

## Demo

A supported answer and a refusal from the current application:

![A cited answer verified against retrieved evidence](docs/screenshots/ui-answer.jpg)

![RepoMind declining a question without sufficient supporting evidence](docs/screenshots/ui-refusal.jpg)

Screenshots demonstrate individual outcomes. They are not a measure of overall
accuracy. See the [validation report](docs/PROJECT_AUDIT.md) for test evidence,
benchmark scope, and remaining limitations.

## Architecture

![RepoMind architecture](docs/diagrams/architecture.svg)

Indexing runs in a background process. The query path reads the saved local
index and does not contact GitHub. Optional cloud generation sends the question
and retrieved evidence to the configured provider.

| Stage | Implementation |
|---|---|
| Ingestion | GitHub REST/GraphQL → checkpointed JSON |
| Processing | Token-based chunks with metadata → relationship graph |
| Indexing | `qwen3-embedding:0.6b` through Ollama → Chroma + BM25 |
| Retrieval | Dense 30 + sparse 30 → RRF pool 40 → top 20 reranked → top 6 |
| Generation | `qwen2.5:7b-instruct` locally; optional hosted model |
| Verification | Citation resolution + claim-level NLI with `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| Interface | Streamlit, evidence panels, citation links, graph, Markdown export |

The reranker is `BAAI/bge-reranker-v2-m3`. Adaptive retry is disabled by default
and limited to one correction when enabled. Graph expansion is optional and disabled by default. See [design decisions](docs/DECISIONS.md) and
[all architecture/UML diagrams](docs/diagrams/README.md).

## Quick start

Requires Python 3.11 and [Ollama](https://ollama.com/). The reference environment
is macOS on Apple Silicon with 16 GB RAM. Initial setup needs network access
and several GB of storage for packages and models.

```bash
git clone https://github.com/sairamsrujan/RepoMind.git
cd RepoMind
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5:7b-instruct
python scripts/start.py
```

The launcher preserves `.env` settings; `--local` explicitly selects local generation.
It checks Ollama and model availability. Set `GITHUB_TOKEN` in `.env` for authenticated
GitHub access and PR/review ingestion through GraphQL. Then open
[localhost:8501](http://localhost:8501), enter a public repository, and select
**Index / Open**. The reranker and NLI model download on their first use.

The repository does not include downloaded indexes or model weights. A new clone
starts without indexed repositories. [Detailed setup and troubleshooting](HOW_TO_RUN.md).

## Testing and evaluation

```bash
# Deterministic tests; no model downloads or hosted inference
python -m pytest -m "not integration"

# Full suite with local models and available integration fixtures
GENERATION_PROVIDER=ollama JUDGE_CHAIN=ollama:qwen2.5:7b-instruct \
  python -m pytest --integration -rs

# File formats and local Markdown links
python scripts/audit_project.py

# Run after indexing a repository; choose a question supported by its history
python scripts/demo_check.py --repo owner/name --question "Your supported question"

# Full local benchmark, writing to a fresh timestamped directory
bash scripts/run_full_evaluation.sh
```

Integration tests report missing model/index prerequisites as skips. The supplied
CI workflow selects the deterministic suite. Benchmark outputs bind checkpoints to code,
datasets, configuration, and corpus hashes to prevent incompatible resumption.
The full evaluation uses local generation and judging; the judge therefore
is **not independent** of the answerer.

The December 2026 study compares RepoMind with an earlier configuration, a standard RAG
pipeline and a plain language model on the same 250 questions from five projects. Its
measurements and analysis scripts are in the
[study data folder](docs/paper/ieee-conference/source/README.md).

Historical results remain available under [`results/`](results/README.md).
Older numbers were produced before guard and evaluation corrections and must
not be presented as current accuracy. Current evidence and limitations are
recorded in the [validation report](docs/PROJECT_AUDIT.md).

## Limitations

- Retrieval covers the indexed snapshot, not all repository history. Nested
  GraphQL connections have limits; API failures can leave partial coverage.
- NLI is probabilistic and has a 512-token input limit; long passages are also
  checked in overlapping windows. Entailment does not check causal direction, so
  a verified answer can still reverse a cause stated in its source. Supported
  questions can produce source excerpts or refusals; measure verified answer
  yield separately.
- Graph links inferred from text and release timing are explanatory heuristics,
  not proof of closure or release ancestry.
- Hosted models, quotas, and availability change. Local models and downloaded
  caches are needed for offline operation.
- Designed for local, single-user use. Do not expose it as a public service
  without authentication and a separate concurrency/security review.

## Documentation

[Setup](HOW_TO_RUN.md) · [Documentation index](docs/README.md) ·
[Design decisions](docs/DECISIONS.md) · [Contributing](docs/CONTRIBUTING.md) ·
[Environment and restore](docs/ENVIRONMENT.md) · [Validation](docs/PROJECT_AUDIT.md)

[Plain classroom diagrams and comparison](docs/diagrams/classroom/README.md).

[MIT License](LICENSE).
