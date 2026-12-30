"""Recompute paper metrics from the archived IDs with standard-library Python."""
import json
import statistics
from collections import Counter
from pathlib import Path

root = Path(__file__).parent
rows = [json.loads(line) for line in (root/'measurements/rankings.jsonl').read_text().splitlines()]
cases = [json.loads(line) for line in (root/'measurements/cases.jsonl').read_text().splitlines()]

def source(record):
    return record.split('#',1)[0]

def scores(row, method):
    relevant = set(map(source,row['gold']))
    top = list(map(source,row['rankings'][method][:6]))
    recall = len(relevant.intersection(top)) / len(relevant)
    rr = next((1/i for i,item in enumerate(top,1) if item in relevant), 0.)
    assert recall == row['recall6'][method] and rr == row['rr6'][method]
    return recall, rr

if len({(r['project'],r['id']) for r in rows}) != 215 or len(cases) != 10:
    raise ValueError("Incomplete study")
for group in ['all', 'project', 'type']:
    keys = ['all'] if group=='all' else sorted({r[group] for r in rows})
    for key in keys:
        part = rows if group=='all' else [r for r in rows if r[group]==key]
        for method in ['bm25','dense','fused']:
            values=list(zip(*(scores(r,method) for r in part)))
            print(key,method,len(part),'recall@6',round(statistics.mean(values[0]),5),
                  'MRR@6',round(statistics.mean(values[1]),5))
diffs = [scores(r,'fused')[0]-scores(r,'bm25')[0] for r in rows]
print('Fusion vs BM25',Counter('gain' if d>0 else 'loss' if d<0 else 'tie' for d in diffs))
print('Display outcomes',Counter((r['kind'],r['mode']) for r in cases))
