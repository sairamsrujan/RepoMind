"""Bind resumable evaluation outputs to the code, corpus and configuration."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import config


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else 'missing'


def fingerprint(ctx, entries, metrics, extra=None):
    root = config.PROJECT_ROOT
    paths = [root / n for n in ('config.py', 'providers.py', 'query_pipeline.py')]
    for directory in ('core', 'ingest', 'process', 'index', 'retrieval', 'generation', 'guard', 'eval'):
        paths.extend(sorted((root / directory).glob('*.py')))
    code = {str(p.relative_to(root)): _hash(p) for p in paths}
    # Only explicitly allow non-secret configuration; never serialize keys.
    prefixes = ('ENABLE_', 'DENSE_', 'SPARSE_', 'RRF_', 'MMR_', 'FINAL_', 'NLI_',
                'GRAPH_EXPANSION_', 'RETRY_', 'CHUNK_', 'GENERATION_')
    settings = {k: v for k, v in vars(config).items()
                if k.startswith(prefixes) and 'KEY' not in k
                and isinstance(v, (str, int, float, bool, list))}
    settings.update(embedding=config.EMBEDDING_MODEL, reranker=config.RERANKER_MODEL,
                    judge_chain=config.JUDGE_CHAIN, device=config.TORCH_DEVICE)
    manifest = json.loads(ctx.manifest_path.read_text())
    identity = dict(code=code, settings=settings, repo=ctx.ref.full_name,
                    corpus_sha256=_hash(ctx.chunks_path), graph_sha256=_hash(ctx.links_path),
                    coverage=manifest.get('coverage'), pipeline=manifest.get('pipeline'),
                    dataset_sha256=hashlib.sha256(json.dumps(
                        [e.to_dict() for e in entries], sort_keys=True).encode()).hexdigest(),
                    metrics=sorted(metrics), extra=extra)
    return identity


def bind_run(path: Path, identity: dict, checkpoints=()) -> dict:
    """Reject stale/legacy checkpoints rather than mixing incompatible rows."""
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded.get('identity') != identity:
            raise ValueError('Evaluation inputs changed; use a fresh output directory.')
        return recorded
    if any(p.exists() for p in checkpoints):
        raise ValueError('Unbound historical results exist; use a fresh output directory.')
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=config.PROJECT_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = 'unavailable'
    recorded = dict(revision=revision, identity=identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(recorded, indent=2) + '\n')
    temporary.replace(path)
    return recorded
