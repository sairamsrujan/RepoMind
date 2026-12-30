# Project validation — September 2026

RepoMind implements repository-history retrieval, cited generation, and
verification in a local Streamlit application. This review found and repaired
functional defects, reconciled the documentation and diagrams, and exercised
local integration paths. Passing checks do not establish perfect accuracy.

## Review scope

Review covered the first-party application modules, tests, evaluation datasets,
scripts, Markdown, configuration, saved result formats, the 11 presentation SVGs,
and eight additional classroom SVGs with an editable diagrams.net file.
`scripts/audit_project.py` checks the current working tree. The saved
[audit inventory](audit_inventory.json) reflects the September review layout
and includes each file's size, SHA-256, and structural check. Python AST,
JSON/JSONL, SVG/drawio XML, TOML, INI, CSV, shell syntax, image markers/checksums, and local Markdown
file links are checked. YAML CI configuration is reviewed separately.

Ignored environments, third-party binaries, model caches, downloaded repository
data, credentials, and personal academic working files are not published source.
Structural checks cannot prove semantic correctness. A dataset evidence ID
resolving in an index does not independently validate its reference answer.

## Corrections

| Area | Reproduced problem | Resulting behavior |
|---|---|---|
| Display policy | Rejected drafts could be displayed; strict NLI could also hide relevant evidence | Withhold rejected text; show exact source excerpts for valid cited drafts without contradictions, otherwise refuse |
| Verification | Neutral or uncited claims could count as grounded | Every factual claim must be positively entailed |
| Claim formatting | Citations after punctuation became separate claims; generic headings and abbreviations failed NLI | Keep trailing citations with their sentence; preserve abbreviations; ignore only content-free headings |
| Provider fallback | Interactive generation skipped the configured chain; local inference could run repeatedly | Skip duplicate cloud attempts, share a time budget, rotate without global mutation, and run local fallback once |
| Model loading | Cached cross-encoders still attempted network metadata reads | Load complete local caches first |
| Recovery | Repeating generation without explaining rejection often repeated the same failure | One bounded wider-retrieval retry includes claim-level feedback and is verified again |
| Citation resolution | Invented split suffixes passed; abbreviated SHAs differed across checks | Shared exact/unambiguous resolver for references, NLI, and UI |
| Dates and graph filters | Chroma rejected string ranges; graph neighbors escaped filters | Filter known date values and apply the same predicate to neighbors |
| Registry and deletion | Bad manifests, active ingestion, or symlinks could break safe handling | Typed manifest validation, active-job locking, and symlink rejection |
| Ingestion | Live locks aged out; failures and resumes misrepresented progress/coverage | Preserve active ownership, failure state, and original snapshot dates |
| Statistics | Split chunks inflated source totals | Count distinct source records |
| Evaluation | Duplicate chunks inflated nDCG; guard ablations and refusal citation credit were inconsistent | Correct deduplication, isolated configurations, displayed-answer scoring, and false-refusal reporting |
| Provenance | Stale checkpoints could mix code/corpus/model settings | Bind runs to source, dataset, corpus, graph, and non-secret configuration hashes |
| Startup | Opening a URL did not start the app or its local model service | A documented launcher checks model tags and starts local Ollama when necessary |
| Documentation | Historical metrics, timing claims, and graph labels overstated support | Separate historical evidence and state graph/guard limitations explicitly |

The guard's entailment/contradiction thresholds were not lowered to increase
answer yield. Refusal is a useful outcome for insufficient evidence, but refusing
answerable questions is a failure and must be measured separately.

## Evidence recorded during the review

- Initial complete live suite after the first repair pass: **303 passed, no
  failures or skips**. This exercised local embeddings, indexing, retrieval,
  generation, NLI, injection resistance, and evaluation paths.
- A fresh isolated Python 3.11 environment installed successfully from the local
  macOS wheelhouse. **291 deterministic tests passed**, with 12 live tests
  deselected. `pip check` reported no broken requirements. This is not a fresh
  Linux or online-install result.
- Latest deterministic suite after citation-formatting/recovery changes:
  **312 passed, 12 integration tests deselected**. The final complete run,
  including the API deadline regression and all 12 integration tests, passed
  **324 tests, no failures or skips**.
- The repaired fixture demo passed seven checks, with one warning because
  hosted generation was deliberately disabled.
- Live REST/GraphQL fetching against `sairamsrujan/RepoMind` succeeded:
  33 commits, one release, zero issues/PRs in the requested window. Reusing
  each completed checkpoint returned the same count. Empty PR/issue responses
  exercise API access, not pagination on those endpoints.
- All 12 datasets parsed and all referenced evidence IDs resolved in their saved
  indexes. Six saved indexes loaded; the earlier audit checked dense/sparse/chunk
  ID agreement and parsed 262 raw JSON files.
- Browser checks confirmed invalid-URL feedback, index reuse, repository panels,
  graph rendering, and evaluation controls. The final UI returned a verified
  Pydantic runtime-dependency answer, source excerpts for `ascii_only`, and a
  refusal for the unsupported `field_validator_v3` premise. Citation links
  resolve to the matching source URLs. Session history updates. Markdown
  formatting and links pass tests; the embedded browser did not expose a
  completed file-download event. Desktop-browser confirmation was left
  uncompleted because the browser was in use.
- All 19 SVGs were XML-parsed and rendered. The eight-page drawio file has
  unique cell IDs and valid parent references. The comparison page loads all
  16 original/classroom image assets. The 16 comparison diagrams were also
  checked for overlapping text and labels outside their viewports in the browser. Labels were compared with code;
  browser geometry checks found no overlapping text or labels outside the SVG
  viewport. These are simplified diagrams, not exhaustive executable contracts. The
  new [classroom folder](diagrams/classroom/README.md) uses ordinary black-and-white
  notation and keeps the presentation versions available for comparison.

## Benchmarks and interpretation

The full local run under `results/validation-2026-09-27/` was interrupted when the
session stopped. One 30-question Click abstention report finished; a Requests
run remained partial. It predates the September 28 formatting/recovery changes
and is **not a completed current benchmark**. The full mixed-set benchmark and
ablation must not be described as completed. The runner is resumable only with
matching inputs; changed source requires a fresh directory.

Older results remain available for transparency, with warnings in the README,
results index, and application. Earlier abstention scoring could count rejection
without proving the draft was withheld; older ablations did not isolate guard
behavior correctly. Those numbers do not establish current accuracy.

The golden sets include model-generated questions and answers. Independent human
review and a held-out set are still needed for an academic performance claim.
Local self-judging is diagnostic and is not independent grading. Source/corpus
hashes improve reproducibility but do not hash installed model weights or vector
store bytes.

## External providers

The provider inventories were checked, and retired default IDs were replaced.
Inventory membership is not proof of inference access: both listed Gemma free
variants returned HTTP 404, and the tested Qwen free route returned HTTP 429.
The free OpenRouter Ling route returned a real cited completion and is now the
configured default cloud alternative.

Live, source-backed checks exercised:

- Groq `openai/gpt-oss-20b`: FastAPI benchmark and Pydantic wheel-dependency
  questions returned supported answers; `ascii_only` exposed the NLI limitation.
- Groq `openai/gpt-oss-120b`: same three diagnostic questions, with actual model
  identity recorded. It did not resolve the NLI limitation on the terse commit.
- OpenRouter `inclusionai/ling-3.0-flash-sante:free`: a controlled primary failure
  produced a positively verified FastAPI answer in about 6 seconds including
  initial verifier loading.
- Local `qwen2.5:7b-instruct`: a controlled cloud failure produced the same
  positively verified answer. Observed generation/verification times varied
  from about 2 seconds when warm to 17 seconds after model switching.

The app launches with the existing API configuration. `--local` is an explicit
local override. Other providers were checked for inventory access, not complete
inference quality or account pricing. Free-tier availability can change.

No GitHub push, pull request, or remote repository edit was performed for this
repair. The changes remain local. User progress-report PDFs were preserved;
they are inventoried without a claim of academic or layout review.

## Remaining boundaries

- The corpus covers downloaded history, not the complete source tree or AST.
  GraphQL nested connections are capped; PR creation dates and issue update
  dates have different window semantics. Read ingestion warnings.
- Graph links inferred from closing text or the next release are not proof of
  issue closure, branch ancestry, or inclusion in a particular release.
- NLI is probabilistic and truncates inputs at 512 tokens. Long evidence,
  technical syntax, and compound claims can cause false refusals or false passes.
- Saved ready indexes retain their original window. Changing Months does not
  refresh them. Rebuilds are not an atomic whole-index swap; preserve important
  snapshots before rebuilding.
- The application is intended for local, single-user use. Cloud rotation no
  longer mutates global model settings; this is still not a multi-tenant service.
- Direct dependency pins do not fully lock transitive packages or model weights.
  A complete benchmark, fresh-platform installation, and every hosted-provider
  combination are separate acceptance claims.
