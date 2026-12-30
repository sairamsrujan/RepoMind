# Design decisions

## Repository history as the evidence source

RepoMind indexes commit messages, PR descriptions and reviews, issue text, and
release notes. These records explain motivation and decisions. Source-tree
analysis, AST parsing, and full diff ingestion are outside the implemented scope.
The chunker can include file summaries when raw records contain them; normal
commit-list ingestion does not fetch detailed patches.

## Hybrid retrieval

Dense embeddings retrieve semantic matches; BM25 complements them for exact
identifiers such as PR numbers and commit SHAs. Reciprocal rank fusion combines
rankings without comparing incompatible score scales. Defaults are 30 candidates
per channel, RRF constant 60, and a fused pool of 40.

MMR selects 12 candidates with relevance/diversity weight 0.5. The cross-encoder
reranks those candidates into six evidence chunks. These are engineering defaults,
not proven universal optima. Diversification can discard relevant near-duplicates,
and reranking adds latency. Use the ablation harness to measure the tradeoff.

Optional graph expansion adds bounded neighbors after MMR, then reranks the
combined pool. It is disabled by default. Graph links may be inferred from text
and chronology; they are not authoritative release provenance.

## Citation validation and NLI

The reference validator resolves citations only against retrieved evidence,
including exact split IDs and unambiguous abbreviated commit SHAs. The NLI model
checks each parsed claim against its cited text. An answer passes only when it
has citations and every parsed claim is positively entailed. Sentence parsing
keeps post-sentence citations with their claims and ignores only conventional
content-free headings such as “Answer” and “Summary”.

The entailment threshold is 0.5. If entailment does not pass, combined-evidence
contradiction at 0.6 labels a claim contradicted; other outcomes remain unverified.
Both outcomes prevent the draft from being displayed. When a draft has valid
citations and no contradicted claims, the UI may show verbatim
paragraphs from those sources. This is labelled “Source excerpts”, never a
verified explanation. Contradictions, invalid citations, and entirely uncited drafts
still cause a refusal. Uncited generated sentences are never displayed. NLI scores are not calibrated guarantees of truth.

Generation is instructed to answer the question directly, keep sentences
self-contained, and omit unsupported relationships. This reduces avoidable
refusals without changing the guard thresholds. Adaptive retry is disabled by
default and performs at most one new generation after widening retrieval and
disabling MMR. It passes the rejected draft and claim-level verification feedback
to the answerer, then verifies the replacement from scratch. Rejected generated
text is withheld even when retry is disabled. Source excerpts do not earn
verified-answer or answer-citation credit in evaluation.

## Local models and hosted fallback

Ollama provides local embeddings and generation. Cross-encoders run on CPU by
default because earlier Apple GPU runs were unstable. Cached model weights are
required for offline use. Hosted generation first uses the configured endpoint.
Fast quota rejection can rotate models on that endpoint. The interactive app
then tries configured cloud alternatives within a time budget before one local
fallback. Rotation passes the model per call instead of mutating global config.
The UI and evaluation record the actual answering model. Provider model IDs can
retire; inventory membership is not proof of inference access or quality.

Changing the embedding model or chunker invalidates existing indexes. Model tags
and pinned package versions improve repeatability but are not immutable weight
hashes or an unattended-operation guarantee.

## Evaluation stays separate

The live application imports no evaluation modules. The UI launches evaluations
as subprocesses. This keeps judging optional and allows the application to run
without benchmark datasets.

Evaluation distinguishes retrieval quality, citation overlap with gold evidence,
answer yield, refusals on answerable questions, and refusals on unanswerable
questions. Model-judged faithfulness and relevancy are diagnostic scores, not the
standard RAGAS implementation. A local model judging its own output is explicitly
not independent evaluation.

New runs bind resumable checkpoints to code, settings, dataset, and corpus hashes.
Legacy artifacts are retained with historical labels; they do not establish
current guard effectiveness. See [validation](PROJECT_AUDIT.md).
