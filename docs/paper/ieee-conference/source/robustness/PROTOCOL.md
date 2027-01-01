# Robustness checks: protocol (written before any of these runs was started)

Written 31 Dec 2026, about 19:25 IST, after the paper was submitted and before any row below existed.
The results are reported as they come out, whichever way they point. Nothing in RepoMind is
changed for these runs, and nothing will be tuned after seeing them.

1. **Completing the baseline run.** The baseline run of 17 Dec stopped before its last three
   Pydantic questions (all fictional-premise), because the local model server stopped. They are
   run now with the archived first-version code (`ablation/v1_code/`, same SHA-256 hashes as in
   `e2e/run1/provenance.json`), the same indexes, models, prompt, temperature and CPU setting.
   The four fictional-premise Pydantic questions that were already logged are run again as a
   check; the logged rows stay in the results, only the three missing rows are added.
2. **A second generator.** RepoMind exactly as released, with Llama-3-8B-Instruct
   (Ollama `llama3:latest`, digest 365c0bd3c000) in place of Qwen2.5-7B-Instruct. All 250 questions.
   Measures: verified answers among the 215 answerable questions; verified answers among the 35
   fictional-premise questions; precision under the independent fact checker (same rules as
   `comparison/PROTOCOL.md`) for all drafts and for the verified answers only.
3. **A repeated run.** RepoMind exactly as released, with Qwen2.5-7B-Instruct, all 250 questions
   once more. Measures: verified answers, verified fictional premises, and the number of questions
   with the same outcome (verified or not) as in the first run.

Times are not reported for these runs, because the laptop is used for other work meanwhile.
If a run does not finish before the paper has to be uploaded, it is left out and that is said here.

## Notes on what happened (added later the same evening)

* Run 1 was first started with an argument that the archived code reads as "no MMR", because the
  run script had been changed for the later version. The check against the logged rows showed it
  after two rows. Both rows were thrown away, and the run was repeated with `use_mmr=True`, the
  setting of the original run. The four repeated questions then retrieved the same six passages as
  in the log and ended in the same refusal.
* Run 2 was stopped once and started again before it had produced a row, to let the short guard
  re-check of the three new baseline rows go first.
* Run 2 finished on 31 Dec 2026, 23:15 IST, with all 250 questions, and was scored once. Every question
  retrieved the same six passages as in the Qwen run. Its verified answers were supported more often than
  Qwen's (70 of 133 against 51 of 132), and it verified one fictional-premise question, `psf/requests`
  `auto-unanswerable-005`. RepoMind keeps Qwen as its generator: the development split, the support labels and
  the author's blind check all belong to the Qwen run, and changing the main system after seeing a result
  would break the rule above.
* `extra_measures.py` was added after the scores of run 2 were known. It gives the 95% interval of the guard's
  effect on precision (the function of `comparison/paired_tests.py`) and the mean length of the verified answers.
* Run 3 finished on 1 Jan 2027, 03:41 IST, with all 250 questions, and was scored once. It verified 128 of the 215
  answerable questions (132 in the first run) and no fictional-premise question, with the same outcome on 181 of 215.
  The checker supported 60 of the 128 answers (46.9%), against 51 of 132 (38.6%) in the first run. Because this
  difference is large for two runs of one system, it was checked: the code hashes, settings, Ollama version and
  retrieved passages are the same, and all 92 questions whose drafts came out word for word the same got the same guard
  result and the same checker scores (`repeat_check.py`, added after the scores were known). The rest comes from the
  sampled drafts (temperature 0.1). The paper keeps the first run in its tables, because the labels, the author's check
  and all comparisons belong to it, and reports this run beside it.
* In `repeat_run/e2e.jsonl` one personal email address, quoted from a public FastAPI commit message, was replaced by
  "email removed". Nothing else in the logs was changed.
