"""Validate first-party file formats and emit a reproducible file inventory.

Read-only by default. Excludes ignored runtime data, environments and secrets.
Use --out docs/audit_inventory.json to save the inventory after a review.
This is structural validation, not proof of semantic correctness.
"""
from __future__ import annotations

import argparse
import ast
import configparser
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import struct
import zlib
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def audit():
    from eval.golden_set import load_golden_set, validate_golden_set
    names = subprocess.check_output(
        ['git', 'ls-files', '-c', '-o', '--exclude-standard', '-z'],
        cwd=ROOT).decode().split('\0')
    records, failures = [], []
    removed = set(subprocess.check_output(['git', 'ls-files', '-d', '-z'],
                                         cwd=ROOT).decode().split('\0')) - {''}
    for name in sorted(set(filter(None, names))):
        if name == 'docs/audit_inventory.json':
            continue  # do not hash the inventory into itself
        path = ROOT / name
        if name in removed:
            continue  # tracked removals are part of the current working changes
        if not path.is_file():
            failures.append(f'{name}: missing tracked file')
            continue
        raw = path.read_bytes()
        check = 'inventoried (manual/content review required)'
        try:
            if path.suffix == '.py':
                ast.parse(raw.decode('utf-8'), filename=name)
                check = 'Python AST parsed'
            elif path.suffix == '.json':
                json.loads(raw)
                check = 'JSON parsed'
            elif path.suffix == '.jsonl':
                if name.startswith('eval/datasets/'):
                    validate_golden_set(load_golden_set(path))
                    check = 'Golden-set JSONL schema validated'
                else:  # measurement logs have their own fields
                    for line in raw.decode().split('\n'):
                        if line.strip():
                            json.loads(line)
                    check = 'JSONL parsed'
            elif path.suffix in {'.svg', '.drawio'}:
                ET.fromstring(raw)
                check = 'Diagram XML parsed (visual inspection separate)'
            elif path.suffix == '.png':
                assert raw[:8] == b'\x89PNG\r\n\x1a\n', 'invalid PNG signature'
                offset, types = 8, []
                while offset < len(raw):
                    length = struct.unpack('>I', raw[offset:offset + 4])[0]
                    kind = raw[offset + 4:offset + 8]
                    body = raw[offset + 8:offset + 8 + length]
                    crc = struct.unpack('>I', raw[offset + 8 + length:offset + 12 + length])[0]
                    assert zlib.crc32(kind + body) == crc, 'PNG checksum mismatch'
                    types.append(kind)
                    offset += 12 + length
                assert types[0] == b'IHDR' and types[-1] == b'IEND' and b'IDAT' in types
                check = 'PNG signature, chunk checksums and structure checked'
            elif path.suffix in {'.jpg', '.jpeg'}:
                assert raw[:2] == b'\xff\xd8' and raw[-2:] == b'\xff\xd9', 'invalid JPEG markers'
                check = 'JPEG signature and end marker checked (visual inspection separate)'
            elif path.suffix == '.toml':
                tomllib.loads(raw.decode())
                check = 'TOML parsed'
            elif path.suffix == '.ini':
                parser = configparser.ConfigParser()
                parser.read_string(raw.decode())
                check = 'INI parsed'
            elif path.suffix == '.csv':
                rows = list(csv.reader(io.StringIO(raw.decode())))
                assert rows and all(len(r) == len(rows[0]) for r in rows)
                check = 'CSV consistent column counts'
            elif path.suffix == '.sh':
                subprocess.run(['bash', '-n', str(path)], check=True, capture_output=True)
                check = 'Bash syntax checked'
            elif path.suffix == '.md':
                for target in re.findall(r'\]\(([^)\s]+)\)', raw.decode()):
                    if target.startswith(('#', 'http:', 'https:', 'mailto:')):
                        continue
                    target = unquote(target.split('#')[0])
                    if target and not (path.parent / target).exists():
                        failures.append(f'{name}: missing relative link {target}')
                check = 'UTF-8 and relative Markdown file links checked'
        except Exception as exc:
            failures.append(f'{name}: {type(exc).__name__}: {exc}')
            check = 'FAILED'
        records.append(dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                            structural_check=check))
    return dict(scope='Git-tracked and non-ignored first-party files; excludes ignored local/runtime data',
                file_count=len(records), removed_tracked_files=sorted(removed),
                failures=failures, files=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = audit()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"{result['file_count']} files inventoried; {len(result['failures'])} structural failures")
    for failure in result['failures']:
        print(failure)
    return bool(result['failures'])


if __name__ == '__main__':
    raise SystemExit(main())
