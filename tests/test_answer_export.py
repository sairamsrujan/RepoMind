"""Check export content without importing Streamlit's application entry point."""
import ast
from pathlib import Path
import re

from generation.answerer import _CITATION_RE, normalise_citation_brackets
from guard.reference_validator import resolve_citation_ids


def export_functions():
    tree = ast.parse((Path(__file__).resolve().parents[1] / 'app.py').read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in {'_answer_markdown', 'linkify_citations'}]
    namespace = dict(re=re, _CITE_RE=_CITATION_RE,
                     normalise_citation_brackets=normalise_citation_brackets,
                     resolve_citation_ids=resolve_citation_ids)
    exec(compile(ast.Module(body=selected, type_ignores=[]), 'app-export', 'exec'), namespace)
    return namespace


def test_export_retains_question_links_and_verification_status():
    funcs = export_functions()
    answer = dict(slug='acme_widgets', question='Why add caching?', text='To speed up lookups [pr_1].',
                  citations_ok=True, grounded=True, n_unverified=0,
                  chunks=[dict(chunk_id='pr_1', source_type='pr', date='2026-01-01',
                               github_url='https://github.com/acme/widgets/pull/1')])
    exported = funcs['_answer_markdown'](answer)
    assert '**Question:** Why add caching?' in exported
    assert '[`pr_1`](https://github.com/acme/widgets/pull/1)' in exported
    assert 'Grounded (NLI): yes' in exported
    assert 'Source excerpts only: no' in exported


def test_excerpt_content_is_not_rewritten_as_links():
    funcs = export_functions()
    excerpt = '````text\nSource mentions [pr_1] and ``` syntax.\n````'
    chunks = [dict(chunk_id='pr_1', github_url='https://github.com/acme/widgets/pull/1')]
    assert funcs['linkify_citations'](excerpt, chunks) == excerpt
    assert 'https://github.com/acme/widgets/pull/1' in funcs['linkify_citations']('[pr_1]\n\n' + excerpt, chunks)
