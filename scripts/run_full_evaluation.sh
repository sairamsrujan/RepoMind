#!/usr/bin/env bash
# Fresh, local evaluation; pass the same output root to resume unchanged inputs.
# Usage: bash scripts/run_full_evaluation.sh [all|mixed|abstention|ablation] [output-root]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
STAGE="${1:-all}"
case "$STAGE" in all|mixed|abstention|ablation) ;; *) echo 'Invalid stage' >&2; exit 2 ;; esac
OUT="${2:-results/run-$(date -u +%Y%m%dT%H%M%SZ)}"
# Explicitly local: never consume paid inference through an inherited .env.
export GENERATION_PROVIDER=ollama
export JUDGE_CHAIN="ollama:${GENERATION_MODEL:-qwen2.5:7b-instruct}"
REPOS=(pallets/click psf/requests psf/black pydantic/pydantic fastapi/fastapi acme/widgets)
for stage in abstention mixed; do
  [[ "$STAGE" == all || "$STAGE" == "$stage" ]] || continue
  for repo in "${REPOS[@]}"; do
    slug="${repo//\//_}"
    suffix=""
    [[ "$stage" != abstention ]] || suffix="_abstention"
    "$PY" -m eval.run --repo "$repo" \
      --dataset "eval/datasets/${slug}${suffix}.jsonl" \
      --out "$OUT/$stage-$slug"
  done
done
if [[ "$STAGE" == all || "$STAGE" == ablation ]]; then
  "$PY" -m eval.ablation --repos pallets/click,psf/requests --limit 20 --out "$OUT/ablation"
fi
echo "Evaluation complete: $OUT"
echo 'The local judge is the answerer model; these are diagnostic, not independent scores.'
