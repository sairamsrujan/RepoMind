"""Start RepoMind after checking Ollama and the configured model tags.

Usage: .venv/bin/python scripts/start.py [--local] [--port 8501]
Existing environment settings are preserved unless --local is supplied.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def missing_models(tags: dict, required: list[str]) -> list[str]:
    available = {item.get('name') for item in tags.get('models', [])}
    return [name for name in required if name not in available]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='Use local generation and judging')
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    if args.local:
        os.environ['GENERATION_PROVIDER'] = 'ollama'
    import config
    import requests
    if args.local:
        os.environ['JUDGE_CHAIN'] = f'ollama:{config.GENERATION_MODEL}'

    host = config.OLLAMA_HOST.rstrip('/')
    def tags():
        response = requests.get(f'{host}/api/tags', timeout=3)
        response.raise_for_status()
        return response.json()

    try:
        inventory = tags()
    except (requests.RequestException, ValueError):
        local = urlparse(host).hostname in {'localhost', '127.0.0.1', '::1'}
        executable = shutil.which('ollama')
        if not local or not executable:
            print(f'Ollama is unavailable at {host}. Start Ollama and try again.', file=sys.stderr)
            return 1
        log = ROOT / '_local' / 'runtime' / 'ollama.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as output:
            subprocess.Popen([executable, 'serve'], stdout=output, stderr=subprocess.STDOUT,
                             start_new_session=True, env={**os.environ, 'OLLAMA_HOST': host})
        print('Waiting for Ollama to start (up to 90 seconds)…', flush=True)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            try:
                inventory = tags()
                break
            except (requests.RequestException, ValueError):
                time.sleep(1)
        else:
            print(f'Ollama did not become ready. Check {log}', file=sys.stderr)
            return 1

    required = [config.EMBEDDING_MODEL]
    if not config.api_generation_enabled() or config.GENERATION_API_FALLBACK:
        required.append(config.GENERATION_MODEL)
    missing = missing_models(inventory, required)
    if missing:
        for name in missing:
            print(f'Missing model. Run: ollama pull {name}', file=sys.stderr)
        return 1
    print(f'Opening RepoMind at http://127.0.0.1:{args.port}; press Ctrl+C to stop.', flush=True)
    try:
        return subprocess.call([sys.executable, '-m', 'streamlit', 'run', 'app.py',
            '--server.address', '127.0.0.1', '--server.port', str(args.port),
            '--server.fileWatcherType', 'none'], cwd=ROOT)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
