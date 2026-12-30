"""Exercise the first causal and first labelled unanswerable mixed-set query per repository."""
import json
import sys
from pathlib import Path

from query_pipeline import answer_query
from retrieval_study import PROJECTS
from scripts.demo_check import _pipeline_for

with Path(sys.argv[1]).open('x') as stream:
    for name in PROJECTS:
        ctx, retriever, answerer, verifier, since, until, _ = _pipeline_for(name)
        rows = [json.loads(line) for line in Path(f'eval/datasets/{ctx.slug}.jsonl').read_text().splitlines()]
        for kind in ['causal','unanswerable']:
            row = next(x for x in rows if x['query_type'] == kind)
            result = answer_query(retriever, answerer, verifier, row['question'], since, until)
            mode = ('empty' if result.empty else 'refusal' if result.refusal or result.declined else
                    'excerpt' if result.evidence_only else 'accepted' if result.guard_pass else 'other')
            case = dict(project=name, id=row['id'], kind=kind, question=row['question'], mode=mode,
                        display=result.text, model=result.model, gold=row['evidence'],
                        citations=result.ref_report.valid_citations if result.ref_report else [],
                        retrieved=[c['chunk_id'] for c in result.chunks])
            stream.write(json.dumps(case) + '\n')
            stream.flush()
            print(name, kind, mode, flush=True)
