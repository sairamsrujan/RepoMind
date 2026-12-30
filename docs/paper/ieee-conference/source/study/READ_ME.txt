Evidence supplement for Retrieving Evidence for Questions About GitHub History with RepoMind

Recalculate the tables and counts without any downloads or model inference:
    python3 summarize.py

rankings.jsonl contains the top six passage IDs and the dataset's reference IDs for each question.
cases.jsonl contains ten full application outputs. The citations field records the proposed
draft's resolved references and may be populated even when the final display is a refusal.
Both files are in measurements/. provenance.json records the corpus and dataset hashes,
package versions, embedding digest, working-tree source hashes for retrieval, and base revision.
The recorded revision alone does not identify the full working tree. case_provenance.json
adds source hashes and model settings for the end-to-end run. Model generation can vary.
The paper does not claim that the public repository includes the exact local indexes or working tree.

To rerun inference from the corresponding RepoMind project root, use its project environment,
the five matching indexed repositories, cached reranking and verification models, and a local
Ollama service with qwen3-embedding:0.6b and qwen2.5:7b-instruct. Set OLLAMA_HOST to the
local service URL. Use a new output directory. Set PYTHONPATH to the project root.
    PYTHONPATH=. python /path/to/supplement/retrieval_study.py new-run
    PYTHONPATH=. HF_HUB_OFFLINE=1 GENERATION_PROVIDER=ollama GENERATION_MODEL=qwen2.5:7b-instruct ENABLE_GRAPH_EXPANSION=false ENABLE_ADAPTIVE_RETRY=false python /path/to/supplement/cases.py new-run/cases.jsonl

An exact retrieval rerun needs matching index snapshots. To audit the reported measurements
without those snapshots, use the archived rankings and summarize.py. The five datasets contain
model-generated questions. Reference IDs are labels rather than independently adjudicated truth.
