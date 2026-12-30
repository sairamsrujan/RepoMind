"""Run e2e_study.py with the candidate citation prompt (tested on the dev split first).

Usage (from the RepoMind root, PYTHONPATH=.):
  .venv/bin/python <this> <out-dir> [all|dev|test]
"""
import sys
from pathlib import Path

import generation.prompt as prompt_module

OLD_RULE = '''2. CITATIONS: After every factual claim, cite the supporting chunk inline using
   its identifier in square brackets, e.g. "... was fixed by null-checking
   config [pr_101]." Only cite chunk_ids that appear in the EVIDENCE. You may
   cite more than one, e.g. [pr_101][commit_c0ffee1].'''
NEW_RULE = '''2. CITATIONS: End every sentence that states a fact with at least one citation
   copied exactly from an EVIDENCE header, e.g. "... was fixed by null-checking
   config [pr_101]." Never cite a bare number such as [101] or #101. Only cite
   chunk_ids that appear in the EVIDENCE. You may cite more than one, e.g.
   [pr_101][commit_c0ffee1]. If you cannot cite a statement, leave it out.'''
OLD_GROUND = "evidence does not answer the question, say so plainly."
NEW_GROUND = "evidence does not answer the question, say so plainly in one sentence."

assert OLD_RULE in prompt_module.SYSTEM_PROMPT and OLD_GROUND in prompt_module.SYSTEM_PROMPT
CANDIDATE = prompt_module.SYSTEM_PROMPT.replace(OLD_RULE, NEW_RULE).replace(OLD_GROUND, NEW_GROUND)

if __name__ == "__main__":
    prompt_module.SYSTEM_PROMPT = CANDIDATE
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))
    import e2e_study
    e2e_study.prompt_module.SYSTEM_PROMPT = CANDIDATE
    e2e_study.main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "all")
