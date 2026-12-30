# Plain classroom diagrams

Alternative versions for comparison with the existing presentation diagrams.
These use conventional black-and-white boxes, straight connectors, ordinary
Arial text, and standard flowchart/UML shapes. They avoid gradients, decorative
cards, icons, and ornamental labels. They are editable references for drawing
and explaining the architecture; they are not scans of hand-drawn originals.

| Diagram | File |
|---|---|
| System architecture | [architecture.svg](architecture.svg) |
| Data and query pipeline | [pipeline-detailed.svg](pipeline-detailed.svg) |
| Use cases | [use-case.svg](use-case.svg) |
| Selected classes | [class-diagram.svg](class-diagram.svg) |
| Question sequence | [sequence-query.svg](sequence-query.svg) |
| Activity flow | [activity.svg](activity.svg) |
| Indexing states | [state-indexing.svg](state-indexing.svg) |
| Component dependencies | [component.svg](component.svg) |

Open [repomind.drawio](repomind.drawio) in diagrams.net to edit the eight pages.
SVGs can be viewed directly in a browser or inserted into a report.
Open [index.html](index.html) for a comparison with the presentation versions.

API generation uses the configured providers, with local Ollama as fallback.
Ollama also supplies embeddings. The verifier and reranker run locally. A failed
verification with neutral NLI can show source excerpts. Contradictions, invalid
citations, or an entirely uncited draft produce a refusal. The optional retry is limited to one attempt.
The class/component views show selected relationships, not every field or import.
